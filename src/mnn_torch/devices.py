"""The measured device: its records, its conduction model, and the layers built on it.

Three groups. The measured multistate sweeps as they are read off the measurement; the conduction
model fitted over them, including the Poole-Frenkel forward map and the nonidealities that ride on
it; and the memristive layers that put a conductance pair behind a weight.
"""


# ============================================================================
# Measured device records
# ============================================================================
import numpy as np
from scipy.io import loadmat


def load_SiOx_multistate(data_path) -> np.array:
    experimental_data = loadmat(data_path)["data"]
    experimental_data = np.flip(experimental_data, axis=2)
    experimental_data = np.transpose(experimental_data, (1, 2, 0))
    experimental_data = experimental_data[:2, :, :]

    return experimental_data


def load_SiOx_curves(
    experimental_data, max_voltage=0.5, voltage_step=0.005, clean_data=True
):
    num_points = int(max_voltage / voltage_step) + 1

    data = experimental_data[:, :, :num_points]
    if clean_data:
        data = clean_experimental_data(data)
    voltages = data[1, :, :]
    currents = data[0, :, :]

    return voltages, currents


def clean_experimental_data(experimental_data, threshold=0.1):
    accepted_curves = []
    for idx in range(experimental_data.shape[1]):
        curve = experimental_data[0, idx, :]
        d2y_dx2 = np.gradient(np.gradient(curve))
        ratio = d2y_dx2 / np.mean(curve)
        if ratio.max() < threshold:
            accepted_curves.append(idx)

    return experimental_data[:, accepted_curves, :]


# ============================================================================
# Conduction model and nonidealities
# ============================================================================
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import gaussian_kde, truncnorm
import scipy.constants as const
import torch
from .estimators import sort_multiple_arrays, compute_multivariate_linear_regression, predict_with_multivariate_linear_regression


def disturb_conductance_fixed(G, fixed_conductance, true_probability=0.5):
    """
    Disturbs the conductance by randomly replacing values with a fixed conductance.

    Args:
    - G: The original conductance array (tensor).
    - fixed_conductance: The fixed conductance value to replace randomly selected entries.
    - true_probability: The probability of replacing an entry with the fixed conductance.

    Returns:
    - G: The disturbed conductance array (tensor).
    - mask: The boolean mask indicating which values were replaced.
    """
    mask = torch.rand(*G.shape, device=G.device) < true_probability
    G = torch.where(mask, fixed_conductance, G)
    return G, mask


def disturb_conductance_device(G, G_on, G_off, true_probability=0.1):
    """
    Models stuck devices by probabilistically fixing their conductance to G_off or G_on.

    Args:
    - G (torch.Tensor): Original conductance tensor.
    - G_on (float or torch.Tensor): Maximum conductance value.
    - G_off (float or torch.Tensor): Minimum conductance value.
    - true_probability (float): Proportion of devices to be stuck (0 to 1).

    Returns:
    - torch.Tensor: Updated conductance tensor with probabilistic stuck behavior.
    """
    device = G.device
    G_on = torch.tensor(G_on, device=device, dtype=torch.float32)
    G_off = torch.tensor(G_off, device=device, dtype=torch.float32)

    # Calculate conductance range and median range
    conductance_range = G_on - G_off
    median_range = torch.median(conductance_range)

    # Identify potentially stuck devices based on range criteria
    stuck_mask = (G - G_off).abs() < (0.5 * median_range)

    # Generate a PDF for stuck values using kde
    G_flat = G[~stuck_mask].detach().cpu().numpy()  # Non-stuck conductance values
    kde = gaussian_kde(G_flat)
    kde_samples = kde.resample(len(G_flat)).flatten()

    # Apply truncated normal distribution to mitigate bias near zero
    a, b = (0 - kde_samples.mean()) / kde_samples.std(), float("inf")
    truncated_samples = truncnorm(
        a, b, loc=kde_samples.mean(), scale=kde_samples.std()
    ).rvs(len(G_flat))
    truncated_samples = torch.tensor(
        truncated_samples, device=device, dtype=torch.float32
    )

    # Map stuck devices probabilistically to G_off or G_on
    stuck_values = torch.where(torch.rand_like(G, device=device) < 0.5, G_off, G_on)

    # Generate a random mask to select which devices are stuck
    random_stuck_mask = torch.rand_like(G, device=device) < true_probability

    # Incorporate device-to-device variability using a lognormal distribution
    # (Eq. lognormal). The lognormal model is defined on positive conductance, so
    # operate on |G| to stay valid when G carries a sign (e.g. conv kernels where
    # G = G_pos - G_neg); a positive floor avoids log(0)/NaN that would make the
    # sampling std non-finite. The original sign is restored after sampling.
    G_sign = torch.sign(G)
    G_mag = torch.clamp(torch.abs(G), min=1e-8)
    log_var = torch.clamp(torch.var(torch.log(G_mag)), min=0.0)
    log_std = torch.sqrt(log_var)
    log_mu = torch.log(G_mag) - (0.5 * log_var)
    # Sample per element: draw standard normals and scale by the (scalar) std so
    # the call is shape-safe across backends (mps rejects a 0-dim std against a
    # full-shaped mean), then exponentiate. Equivalent to N(log_mu, log_std**2).
    noise = torch.randn_like(log_mu) * log_std
    variability_samples = G_sign * torch.exp(log_mu + noise)

    # Combine stuck and non-stuck conductance values out-of-place: stuck devices
    # take the fixed stuck value, the rest take the lognormal-perturbed value.
    # An out-of-place select (rather than in-place index assignment) is required
    # because G may be part of an autograd graph when the conductance feeds the
    # differentiable Poole-Frenkel forward map.
    G = torch.where(random_stuck_mask, stuck_values, variability_samples)

    return G


def sample_device_fault(shape, G_on, G_off, true_probability=0.1, sigma_g=0.5,
                        device="cpu", generator=None, stuck_polarity="split"):
    """Draw a *fixed* device-fault realisation, once, for a conductance array.

    This implements the declared fault protocol, in which the
    stuck-device pattern and the device-to-device (D2D) programming spread are
    sampled once per training run and then held fixed, exactly as a physically
    programmed crossbar would behave: a device that is stuck, or programmed off
    its target, stays that way for the rest of training. This is distinct from
    :func:`disturb_conductance_device`, which re-rolls a fresh random fault on
    every forward pass and therefore injects a new, destabilising perturbation at
    every time step rather than a fixed hardware fault.

    The realisation is independent of the live weight values: it records *which*
    devices are stuck (``stuck_mask``), the conductance they are stuck at
    (``stuck_values``), and a per-device multiplicative lognormal D2D factor
    (``d2d_factor``, Eq. lognormal). It is applied later by
    :func:`apply_device_fault` to whatever conductance the current weights map to.

    The ``stuck_polarity`` argument follows the Joksas et al. nonideality
    taxonomy (``StuckAtGOff`` / ``StuckAtGOn``), which separates the two failure
    modes that the symmetric default blends together:

    * ``"off"`` -- stuck-at-G_off: dead / open synapses (cannot conduct). The
      presynaptic line goes silent; a firing-rate homeostat has nothing to act
      on, so this is the natural *negative control* for the homeostasis claim.
    * ``"on"``  -- stuck-at-G_on: shorted / saturated synapses that drive their
      postsynaptic line hyperactive. This is exactly the regime the sigmoidal
      firing-rate regulariser (Eq. homeo) is designed to suppress, so it is
      where homeostatic recovery should be largest.
    * ``"split"`` (default) -- each stuck device is G_off or G_on with equal
      probability, the original symmetric behaviour.

    Args:
    - shape (tuple): Shape of the conductance tensor the fault applies to.
    - G_on, G_off (float): Conductance bounds; stuck devices take one of these.
    - true_probability (float): Fraction of devices that are stuck.
    - sigma_g (float): Lognormal width of the D2D programming spread (Eq. lognormal).
    - device: Torch device for the realisation tensors.
    - generator (torch.Generator, optional): For reproducible realisations.
    - stuck_polarity (str): ``"split"`` | ``"off"`` | ``"on"`` (see above).

    Returns:
    - dict: {"stuck_mask", "stuck_values", "d2d_factor"} torch tensors of `shape`,
      all detached (a fixed hardware realisation, not a function of the weights).
    """
    G_on_t = torch.as_tensor(G_on, device=device, dtype=torch.float32)
    G_off_t = torch.as_tensor(G_off, device=device, dtype=torch.float32)

    def _rand(s):
        return torch.rand(s, device=device, generator=generator)

    def _randn(s):
        return torch.randn(s, device=device, generator=generator)

    stuck_mask = _rand(shape) < true_probability
    if stuck_polarity == "off":
        stuck_values = G_off_t.expand(shape).clone()
    elif stuck_polarity == "on":
        stuck_values = G_on_t.expand(shape).clone()
    elif stuck_polarity == "split":
        stuck_values = torch.where(_rand(shape) < 0.5, G_off_t, G_on_t)
    else:
        raise ValueError(
            f"stuck_polarity must be 'split', 'off' or 'on'; got {stuck_polarity!r}"
        )
    # Multiplicative lognormal D2D spread, mean-preserving (median at the target):
    # G_observed = G_target * exp(N(0, sigma_g^2)).
    d2d_factor = torch.exp(sigma_g * _randn(shape))
    return {
        "stuck_mask": stuck_mask.detach(),
        "stuck_values": stuck_values.detach(),
        "d2d_factor": d2d_factor.detach(),
    }


def apply_device_fault(G, fault):
    """Apply a *fixed* device-fault realisation (from :func:`sample_device_fault`).

    Stuck devices take their fixed stuck conductance; all other devices keep their
    programmed conductance scaled by the fixed per-device lognormal D2D factor. The
    operation is out-of-place so it is safe inside an autograd graph (the surviving
    devices' gradient still flows through ``G``), while the stuck devices and the
    D2D factors are constants that do not move during training.

    Args:
    - G (torch.Tensor): Live conductance tensor from the current weights.
    - fault (dict): Realisation from :func:`sample_device_fault`.

    Returns:
    - torch.Tensor: Conductance with the fixed fault realisation applied.
    """
    sign = torch.sign(G)
    perturbed = sign * torch.abs(G) * fault["d2d_factor"]
    return torch.where(fault["stuck_mask"], fault["stuck_values"], perturbed)


def compute_PooleFrenkel_current_torch(V, c, d_epsilon):
    r"""Differentiable Poole-Frenkel current (Torch), the declared forward map.

    Implements Eq. ``forward-g`` / Eq. ``pf``:

    .. math::
        I = c\, V \exp\!\left( \frac{2e}{k_B T} \sqrt{\frac{e |V|}{4\pi d\varepsilon}} \right)

    At ``T = 20 degC``, with the sign of ``V`` preserved so the map is valid for
    both bias polarities. All operations are Torch ops, so gradients flow through
    ``V``, ``c`` and ``d_epsilon``; this is the differentiable replacement for the
    NumPy :func:`compute_PooleFrenkel_current` used in offline fitting.

    Args:
        V (Tensor): Voltage.
        c (Tensor): Conductance-like prefactor (broadcastable to ``V``).
        d_epsilon (Tensor): Effective oxide-thickness--permittivity product
            (broadcastable to ``V``).

    Returns:
        Tensor: Poole-Frenkel current, same shape as the broadcast of the inputs.
    """
    e = const.elementary_charge
    kT = const.Boltzmann * (const.zero_Celsius + 20.0)
    V_abs = torch.abs(V)
    V_sign = torch.sign(V)
    # The poole-frenkel exponent: (2e/kT) * sqrt(e|V| / (4 pi d_epsilon)). This is
    # algebraically identical to the NumPy reference's (e/kT)*sqrt(e|V|/(pi d_eps))
    # since 2*sqrt(1/4) = 1. Clamp the radicand for numerical stability.
    term = torch.clamp(e * V_abs / (4.0 * np.pi * d_epsilon), min=1e-18)
    exponent = (2.0 * e / kT) * torch.sqrt(term)
    # Clamp the exponent: when a synapse's sampled conductance falls outside the
    # fitted resistance range, the regression can predict an unphysically small
    # d_epsilon and the raw exp() overflows to inf. Bounding the exponent keeps
    # the forward map finite and differentiable without distorting the in-range
    # Response (exp(50) already exceeds any realistic current scale here).
    exponent = torch.clamp(exponent, max=50.0)
    return V_sign * c * V_abs * torch.exp(exponent)


def cholesky_factor_from_covariance(covariance_matrix, device="cpu", dtype=torch.float32):
    """Cholesky factor ``L`` of the PF residual covariance, with pd jitter.

    Precomputing this once (e.g. at layer construction) avoids recomputing a
    ``torch.linalg.cholesky`` on the constant covariance at every forward pass,
    which is the dominant redundant cost in the per-timestep PF sampling.
    """
    Sigma = torch.as_tensor(covariance_matrix, device=device, dtype=dtype)
    jitter = 1e-12 * torch.eye(2, device=device, dtype=dtype)
    return torch.linalg.cholesky(Sigma + jitter)


def sample_PooleFrenkel_parameters_torch(
    G, slopes, intercepts, covariance_matrix, stochastic=True, generator=None,
    cholesky_factor=None, residual=None, return_residual=False,
):
    r"""Sample per-synapse Poole-Frenkel parameters ``(c, d_epsilon)`` from conductance.

    Implements the declared bivariate regression (``pf-regression``):

    .. math::
        [\ln c, \ln(d\varepsilon)]^\top = -\mathbf{m}\,\ln R + \mathbf{b} + \mathbf{E},
        \quad \mathbf{E} \sim \mathcal{N}_2(0, \Sigma)

    With ``R = 1/G``. The regression mean depends on the (trainable) conductance
    ``G`` and so carries gradient; the Gaussian residual ``E`` is treated as
    injected noise and is detached from the graph (stop-gradient), matching the
    declared gradient-flow description. Returns ``c`` and ``d_epsilon`` as
    Torch tensors on ``G``'s device.

    Args:
        G (Tensor): Per-synapse conductance, any shape.
        slopes (array-like): Regression slopes ``m`` for ``[ln c, ln d_epsilon]``.
        intercepts (array-like): Regression intercepts ``b``.
        covariance_matrix (array-like): Residual covariance ``Sigma`` (2x2).
        stochastic (bool): If True, add the ``N(0, Sigma)`` residual; if False,
            return the regression mean only (deterministic).
        generator (torch.Generator, optional): RNG for reproducible sampling.
        cholesky_factor (Tensor, optional): Precomputed Cholesky factor of the
            residual covariance (see :func:`cholesky_factor_from_covariance`). When
            given, the per-call ``cholesky`` is skipped; ``covariance_matrix`` is
            then unused. Pass this from a layer that caches it once at construction.
        residual (Tensor, optional): A frozen ``(*G.shape, 2)`` device-to-device
            residual to reuse instead of drawing a fresh one. Models the variability
            as a fixed per-synapse property (sampled once per run), which also avoids
            the per-timestep ``randn``/matmul. ``cholesky_factor`` is then unused.
        return_residual (bool): If True, also return the residual that was used, so
            a caller can cache it for subsequent forward passes.

    Returns:
        tuple[Tensor, Tensor]: ``(c, d_epsilon)`` with the same shape as ``G``; or
        ``(c, d_epsilon, residual)`` when ``return_residual`` is True.
    """
    device = G.device
    dtype = G.dtype
    m = torch.as_tensor(slopes, device=device, dtype=dtype)
    b = torch.as_tensor(intercepts, device=device, dtype=dtype)

    ln_R = torch.log(1.0 / torch.clamp(G, min=1e-12))
    # Mean of [ln c, ln d_epsilon]: shape (*G.shape, 2).
    # Note: slopes/intercepts come from scipy.linregress (compute_multivariate_
    # linear_regression), whose convention is y = slope*x + intercept, so the
    # prediction uses +slopes here. This is the signed form of the declared
    # Eq. pf-regression (-m ln R + b), where the code's slope already carries the
    # sign; the +convention yields physical d_epsilon ~1e-18 matching the fit.
    mean = ln_R.unsqueeze(-1) * m + b

    drawn_residual = None
    if stochastic:
        if residual is not None:
            # Frozen device-to-device residual (sampled once per run): the
            # variability is a fixed property of each fabricated synapse, so it is
            # not re-rolled every timestep. The weight-dependent mean still updates,
            # so gradients and training-time conductance changes are preserved.
            drawn_residual = residual.to(device=device, dtype=dtype)
        else:
            # Use a precomputed Cholesky factor when supplied (constant across
            # forward passes); otherwise compute it from the covariance. Computing
            # it once at layer construction removes a linalg op from the timestep loop.
            if cholesky_factor is not None:
                L = cholesky_factor.to(device=device, dtype=dtype)
            else:
                L = cholesky_factor_from_covariance(covariance_matrix, device, dtype)
            z = torch.randn(*G.shape, 2, device=device, dtype=dtype, generator=generator)
            drawn_residual = z @ L.T
        ln_params = mean + drawn_residual.detach()  # Stop-gradient on the noise
    else:
        ln_params = mean

    c = torch.exp(ln_params[..., 0])
    d_epsilon = torch.exp(ln_params[..., 1])
    if return_residual:
        return c, d_epsilon, drawn_residual
    return c, d_epsilon


def compute_PooleFrenkel_current(V, c, d_epsilon):
    """
    Computes the Poole-Frenkel current for a given voltage.

    Args:
    - V: The voltage array.
    - c: A coefficient related to the current.
    - d_epsilon: A parameter related to the material's dielectric properties.

    Returns:
    - I: The calculated current array.
    """
    V_abs = np.abs(V)
    V_sign = np.sign(V)
    term = np.maximum(const.elementary_charge * V_abs / (const.pi * d_epsilon), 1e-18)
    I = (
        V_sign
        * c
        * V_abs
        * np.exp(
            const.elementary_charge
            * np.sqrt(term)
            / (const.Boltzmann * (const.zero_Celsius + 20.0))
        )
    )
    return I


def compute_PooleFrenkel_total_current(V, G, slopes, intercepts, covariance_matrix):
    """
    Computes the total Poole-Frenkel current, including deviations based on the regression parameters.

    Args:
    - V: The voltage array.
    - G: The conductance array.
    - slopes: The slopes from the regression model.
    - intercepts: The intercepts from the regression model.
    - covariance_matrix: The covariance matrix for the regression.

    Returns:
    - I: The total current.
    - I_ind: The individual current components.
    """
    R = 1 / G
    ln_R = np.log(R)

    # Predict regression results for ln(R)
    fit_data = predict_with_multivariate_linear_regression(
        ln_R, slopes, intercepts, covariance_matrix
    )

    # Extract coefficients for the Poole-Frenkel equation
    c = np.exp(fit_data[0])
    d_epsilon = np.exp(fit_data[1])

    # Compute individual currents
    I_ind = compute_PooleFrenkel_current(V, c, d_epsilon)

    # Sum currents along the bit lines
    I = np.sum(I_ind, axis=1)
    return I, I_ind


def compute_PooleFrenkel_relationship(V, I, voltage_step=0.005, ref_voltage=0.1):
    """
    Computes the relationship between voltage and current for the Poole-Frenkel model.

    Args:
    - V: Voltage array.
    - I: Current array.
    - voltage_step: Step size for voltage.
    - ref_voltage: The reference voltage to compute resistance.

    Returns:
    - R, c, d_epsilon: The computed resistance, c, and d_epsilon values.
    - V, I: The sorted voltage and current arrays.
    """
    num_curves = V.shape[0]
    R = np.zeros(num_curves)
    c = np.zeros(num_curves)
    d_epsilon = np.zeros(num_curves)

    ref_idx = int(ref_voltage / voltage_step)

    for idx in range(num_curves):
        v = V[idx, :]
        i = I[idx, :]

        # Compute resistance at the reference voltage
        if i[ref_idx] == 0:  # Avoid division by zero
            R[idx] = np.inf
        else:
            R[idx] = v[ref_idx] / i[ref_idx]

        # Fit the Poole-Frenkel current model
        try:
            popt, _ = curve_fit(
                compute_PooleFrenkel_current,
                v,
                i,
                p0=[1e-5, 1e-16],
                bounds=([1e-8, 1e-18], [1e-3, 1e-14]),
                maxfev=10000,  # Increase iterations if needed
            )
            c[idx] = popt[0]
            d_epsilon[idx] = popt[1]
        except RuntimeError as e:
            print(f"Curve fit failed for curve {idx}: {e}")
            c[idx], d_epsilon[idx] = np.nan, np.nan

    # Sort the results
    R, c, d_epsilon, V, I = sort_multiple_arrays(R, c, d_epsilon, V, I)
    return R, c, d_epsilon, V, I


def compute_PooleFrenkel_parameters(
    experimental_data, high_resistance_state=False, ratio=5, ref_voltage=0.1
):
    """
    Computes the Poole-Frenkel model parameters based on experimental data.

    Args:
    - experimental_data: The data used for the calculations.
    - high_resistance_state: Boolean indicating whether to use a high resistance state.
    - ratio: The ratio of the conductance in "on" and "off" states.
    - ref_voltage: Voltage at which each state's reference conductance G = I/V is taken.
      This must match the read voltage ``k_V`` the layer drives the crossbar at. Poole-
      Frenkel is superlinear, so a conductance extracted at a lower voltage under-states
      the current actually drawn at the read voltage: measured I_PF/(V*G) at V=0.5 with
      G taken at 0.1 V is 1.03 at G_off, 2.18 mid-window and 5.20 at G_on, which inflates
      layer outputs 3-9x at initialisation and trains the network saturated. Setting
      ref_voltage = k_V makes G = I(k_V)/k_V exactly, so the Ohmic-equivalent
      normalisation k_I = k_V*k_G is exact per state and what remains is only the genuine
      state-to-state nonlinearity.

    Returns:
    - G_off, G_on: The conductance in the "off" and "on" states.
    - R, c, d_epsilon: The computed resistance, c, and d_epsilon values.
    """
    V, I = load_SiOx_curves(experimental_data)
    R, c, d_epsilon, _, _ = compute_PooleFrenkel_relationship(V, I, ref_voltage=ref_voltage)

    # Convert results to float32 for consistency
    R = R.astype(np.float32)
    c = c.astype(np.float32)
    d_epsilon = d_epsilon.astype(np.float32)

    # Compute G_on and G_off based on the resistance state
    if high_resistance_state:
        G_off = 1 / R[-1]
        G_on = G_off * ratio
    else:
        G_on = 1 / R[0]
        G_off = G_on / ratio

    return G_off, G_on, R, c, d_epsilon


def compute_PooleFrenkel_regression_parameters(
    R, c, d_epsilon, high_resistance_state=False
):
    """
    Computes the regression parameters for the Poole-Frenkel model.

    Args:
    - R: The resistance array.
    - c: The coefficient array.
    - d_epsilon: The dielectric constant array.
    - high_resistance_state: Boolean indicating the state.

    Returns:
    - slopes, intercepts, covariance_matrix: The regression parameters.
    """
    sep_idx = np.searchsorted(
        R, const.physical_constants["inverse of conductance quantum"][0]
    )

    if high_resistance_state:
        x = np.log(R[sep_idx:])
        y_1 = np.log(c[sep_idx:])
        y_2 = np.log(d_epsilon[sep_idx:])
    else:
        x = np.log(R[:sep_idx])
        y_1 = np.log(c[:sep_idx])
        y_2 = np.log(d_epsilon[:sep_idx])

    # Compute regression parameters
    slopes, intercepts, covariance_matrix = compute_multivariate_linear_regression(
        x, y_1, y_2
    )

    return slopes, intercepts, covariance_matrix


# ============================================================================
# Memristive layers
# ============================================================================
import contextlib

import torch
import torch.nn as nn
import numpy as np


def single_nonzero_value(t):
    """``(v, ok)``: the one distinct non-zero value carried by ``t``, and whether
    ``t`` really has at most one.

    ``v`` is returned as a 0-dim tensor (``None`` when ``t`` is all zero, which
    also counts as "at most one"). This is the guard of the memristive layers'
    fast paths: an input drawn from ``{0, v}`` makes the Poole-Frenkel map take
    only two values, ``PF(0) = 0`` and ``PF(k_V v)``, so it can be evaluated once
    on the conductance grid instead of once per (sample, synapse) element. The
    cost is three cheap element-wise reductions over the input, against an
    exp/sqrt over ``batch x size_in x 2*size_out``.

    Sign is handled: a single negative value is accepted (the PF map keeps the
    sign of ``V``), while a mix of positive and negative values is rejected.
    """
    if t.numel() == 0:
        return None, True
    mx = t.amax()
    mn = t.amin()
    if bool(mx == 0) and bool(mn == 0):
        return None, True
    v = mx if bool(mx != 0) else mn
    return v, bool(torch.all((t == 0) | (t == v)))



def pf_superlinearity(c, d_epsilon, R, k_V):
    """Median ratio of the fitted Poole-Frenkel current to the Ohmic-equivalent current
    ``k_V * G`` at the read voltage, over the measured states.

    ``k_I = k_V * k_G`` is the Ohmic unit conversion: exact for a linear device, but
    Poole-Frenkel is superlinear, so dividing a PF column current by it leaves a
    systematic inflation. Measured on this device set at ``k_V = 0.5`` V with the
    reference conductance also taken at 0.5 V: 0.80 min, 2.50 median, 9.28 max. Left
    uncorrected that inflates layer outputs 3-9x at initialisation and trains the network
    saturated (measured: N-MNIST 23.1% vs 69.7% ideal; rescaling the readout recovers
    51.0%).

    Dividing additionally by the median factor removes the systematic part while leaving
    the state-to-state spread -- which is the genuine nonideality -- intact. It is a
    scalar computed once from the device fit, so it changes the operating scale and not
    the physics. note the residual is PF fit error at the read voltage, not a
    normalisation artefact: the two-parameter fit over-predicts the measurement by the
    same median 2.5x, and that limitation belongs in Methods.
    """
    import numpy as np
    c = np.asarray(c, dtype=float); d_epsilon = np.asarray(d_epsilon, dtype=float)
    R = np.asarray(R, dtype=float)
    q, kB, T = 1.602176634e-19, 1.380649e-23, 293.15
    V = float(k_V)
    I_pf = c * V * np.exp((2.0 * q / (kB * T)) * np.sqrt(q * V / (4.0 * np.pi * d_epsilon)))
    ohmic = V / R
    ratio = I_pf / ohmic
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    return float(np.median(ratio)) if ratio.size else 1.0

class MemristiveLinearLayer(nn.Module):
    """
    Custom memristive linear layer.
    This layer simulates the behavior of memristors, optionally applying
    disturbances and non-ideal effects based on the provided configuration.
    """

    def __init__(self, size_in, size_out, memristive_config):
        """
        Initializes the memristive linear layer.

        Args:
        - size_in (int): Number of input features.
        - size_out (int): Number of output features.
        - memristive_config (dict): Configuration dictionary containing:
            - 'ideal': If True, the layer behaves like a standard linear layer.
            - 'disturb_conductance': Whether to disturb conductance values.
            - 'disturb_mode': The mode of disturbance ('fixed' or 'device').
            - 'disturbance_probability': The probability for disturbance.
            - 'G_off', 'G_on': Minimum and maximum conductance values.
            - 'R', 'c', 'd_epsilon', 'k_V': Parameters for non-ideal effects.
        """
        super().__init__()
        self.size_in = size_in
        self.size_out = size_out

        # Load configuration
        self.disturb_conductance = memristive_config.get("disturb_conductance", False)
        self.disturb_mode = memristive_config.get("disturb_mode", "fixed")
        self.disturbance_probability = memristive_config.get(
            "disturbance_probability", 0.1
        )
        # Lognormal D2D width for the fixed-fault ('device_fixed') protocol.
        self.disturbance_sigma_g = memristive_config.get("disturbance_sigma_g", 0.5)
        # Stuck-fault polarity for 'device_fixed': 'split' (G_off or G_on, symmetric
        # default), 'off' (dead/open synapses) or 'on' (shorted/saturated synapses).
        # Load-bearing for the homeostasis stuck-on vs stuck-off mechanism test.
        self.disturbance_stuck_polarity = memristive_config.get(
            "disturbance_stuck_polarity", "split"
        )
        # Cache for the fixed device-fault realisation, as the declared protocol requires:
        # Sampled once on first forward and reused for the rest of the run.
        self._device_fault = None
        self.homeostasis_dropout = memristive_config.get("homeostasis_dropout", False)

        # Initialize weights and biases
        self.weights = nn.Parameter(torch.Tensor(size_out, size_in))
        self.bias = nn.Parameter(torch.Tensor(size_out))
        stdv = 1 / np.sqrt(self.size_in)
        nn.init.normal_(self.weights, mean=0, std=stdv)
        nn.init.constant_(self.bias, 0)

        self.G_off = memristive_config["G_off"]
        self.G_on = memristive_config["G_on"]
        self.R = memristive_config["R"]
        self.c = memristive_config["c"]
        self.d_epsilon = memristive_config["d_epsilon"]
        self.k_V = memristive_config["k_V"]

        # Poole-Frenkel nonlinear forward map, declared as ``forward-g``.
        # When enabled, the per-synapse current is computed from the differentiable
        # PF model with (c, d_epsilon) sampled from the bivariate regression of
        # Eq. pf-regression, instead of the linear Ohmic product I = V * G.
        self.nonlinear = memristive_config.get("nonlinear", False)
        self.pf_slopes = memristive_config.get("pf_slopes")
        self.pf_intercepts = memristive_config.get("pf_intercepts")
        self.pf_covariance = memristive_config.get("pf_covariance")
        self.pf_stochastic = memristive_config.get("pf_stochastic", True)
        if self.nonlinear and (
            self.pf_slopes is None
            or self.pf_intercepts is None
            or self.pf_covariance is None
        ):
            raise ValueError(
                "nonlinear=True requires 'pf_slopes', 'pf_intercepts' and "
                "'pf_covariance' in memristive_config (see "
                "compute_PooleFrenkel_regression_parameters)."
            )
        # Precompute the Cholesky factor of the PF residual covariance once, so the
        # per-timestep PF sampling skips a redundant linalg.cholesky on a constant.
        self._pf_chol = (
            cholesky_factor_from_covariance(self.pf_covariance)
            if (self.nonlinear and self.pf_stochastic)
            else None
        )
        # When True, the PF device-to-device residual is sampled once and frozen
        # for the run (a fixed per-synapse property), rather than re-rolled every
        # Timestep. This is both faster (no per-step randn/matmul) and the more
        # physically faithful reading of device-to-device variability.
        self.pf_frozen_variability = memristive_config.get(
            "pf_frozen_variability", False
        )
        self._pf_residual = None
        # Per-forward-pass cache of (G, k_I, c, d_epsilon); see hold_conductance.
        self._grid_cache = None
        self._grid_held = False

    def forward(self, x):
        """
        Forward pass for the memristive linear layer.

        Args:
        - x (Tensor): Input tensor of shape (batch_size, size_in).

        Returns:
        - Tensor: Output tensor of shape (batch_size, size_out).
        """
        device = x.device

        # Include bias in input
        inputs = torch.cat([x, torch.ones([x.shape[0], 1], device=device)], dim=1)

        # Conductance grid + Poole-Frenkel parameters (reused across the timesteps
        # of one forward pass when the model opens a hold_conductance scope), then
        # the per-synapse currents for this input.
        G, k_I, c, d_epsilon = self._grid_and_params(device)
        return self._currents(inputs, G, k_I, c, d_epsilon)

    def memristive_outputs(self, x, weights_and_bias):
        """
        Computes the memristive layer outputs based on voltage, conductance,
        and current relationships.

        Args:
        - x (Tensor): Input tensor with bias included, shape (batch_size, size_in + 1).
        - weights_and_bias (Tensor): Weights and bias tensor, shape (size_in + 1, size_out).

        Returns:
        - Tensor: Output tensor of shape (batch_size, size_out).
        """
        G, k_I = self._conductance_grid(weights_and_bias)
        c = d_epsilon = None
        if self.nonlinear:
            c, d_epsilon = self._pf_params(torch.unsqueeze(G, dim=0))
        return self._currents(x, G, k_I, c, d_epsilon)


    def _pf_gamma(self):
        """Cached PF superlinearity correction; 1.0 when the linear map is in use."""
        if not getattr(self, "nonlinear", False):
            return 1.0
        g = getattr(self, "_pf_gamma_cached", None)
        if g is None:
            g = pf_superlinearity(self.c, self.d_epsilon, self.R, self.k_V)
            self._pf_gamma_cached = g
        return g

    def _conductance_grid(self, weights_and_bias):
        """Map ``weights_and_bias`` to the interleaved pos/neg conductance grid and
        apply the selected stuck-fault disturbance.  Returns ``(G, k_I)`` with ``G``
        of shape ``(size_in+1, 2*size_out)``; gradient flows through the weights."""
        # Conductance scaling factors
        max_wb = torch.max(torch.abs(weights_and_bias))
        k_G = (self.G_on - self.G_off) / max_wb
        k_I = self.k_V * k_G
        G_eff = k_G * weights_and_bias

        # Map weights to positive and negative conductances
        zero = torch.tensor(0.0, device=weights_and_bias.device)
        G_pos = self.G_off + torch.maximum(G_eff, zero)
        G_neg = self.G_off - torch.minimum(G_eff, zero)
        G = torch.cat((G_pos[:, :, None], G_neg[:, :, None]), dim=-1).reshape(
            G_pos.size(0), -1
        )

        # Disturb conductance based on the selected mode (stuck-at / device faults).
        # Homeostasis is applied at the spike level by the model's regulariser,
        # not here at the conductance level, so the two concerns stay separate.
        if self.disturb_conductance:
            if self.disturb_mode == "fixed":
                G, _mask = disturb_conductance_fixed(
                    G, self.G_on, true_probability=self.disturbance_probability
                )
            elif self.disturb_mode == "device":
                G = disturb_conductance_device(
                    G,
                    self.G_on,
                    self.G_off,
                    true_probability=self.disturbance_probability,
                )
            elif self.disturb_mode == "device_fixed":
                # The declared protocol: sample the stuck mask + D2D spread once
                # (on first forward, when G's shape is known) and hold it fixed.
                if self._device_fault is None:
                    self._device_fault = sample_device_fault(
                        G.shape, self.G_on, self.G_off,
                        true_probability=self.disturbance_probability,
                        sigma_g=self.disturbance_sigma_g, device=G.device,
                        stuck_polarity=self.disturbance_stuck_polarity,
                    )
                G = apply_device_fault(G, self._device_fault)
        return G, k_I

    def _currents(self, x, G, k_I, c, d_epsilon):
        """Per-synapse currents for the bias-augmented input ``x``, summed over
        synapses and differenced pos/neg.  ``(c, d_epsilon)`` are the PF parameters
        of ``G`` (unused on the linear Ohmic rung)."""
        if self.nonlinear:
            # Poole-Frenkel nonlinear map (Eq. forward-g): I = PF(V, c, d_epsilon)
            # per synapse, from (c, d_epsilon) sampled from its conductance. Tested
            # before V is even formed, so the fast path allocates nothing it will
            # not use.
            fast = self._one_value_outputs(x, c, d_epsilon, k_I)
            if fast is not None:
                return fast

        # Voltage calculation
        V = self.k_V * x

        # Compute per-synapse current.
        # V: (batch, size_in+1); G: (size_in+1, 2*size_out) interleaved pos/neg.
        V_b = torch.unsqueeze(V, dim=-1)  # (batch, size_in+1, 1)
        G_b = torch.unsqueeze(G, dim=0)  # (1, size_in+1, 2*size_out)
        if self.nonlinear:
            I_ind = compute_PooleFrenkel_current_torch(V_b, c, d_epsilon)
        else:
            # Linear Ohmic map: I = V * G.
            I_ind = V_b * G_b
        I = torch.sum(I_ind, dim=1)
        I_total = I[:, 0::2] - I[:, 1::2]

        # Output calculation
        y = I_total / k_I
        return y

    def _grid_and_params(self, device):
        """``(G, k_I, c, d_epsilon)`` for the current parameters, reusing the value
        computed earlier in the same :meth:`hold_conductance` scope.

        The conductance grid and the PF regression depend only on the weights, so a
        network that calls this layer once per timestep was re-deriving both on an
        identical grid at every step.  The cache is bounded by the scope a model
        opens around one forward pass -- inside which the parameters cannot change,
        and after which no autograd node is reused -- and is only populated when the
        grid and the PF parameters are deterministic functions of the weights (see
        :meth:`_cacheable`), so it can only ever return what the recomputation
        would have returned.
        """
        if self._grid_cache is not None:
            return self._grid_cache
        bias = torch.unsqueeze(self.bias, dim=0).to(device)
        weights_and_bias = torch.cat([self.weights.t(), bias], dim=0)
        G, k_I = self._conductance_grid(weights_and_bias)
        c = d_epsilon = None
        if self.nonlinear:
            c, d_epsilon = self._pf_params(torch.unsqueeze(G, dim=0))
        if self._grid_held and self._cacheable():
            self._grid_cache = (G, k_I, c, d_epsilon)
        return G, k_I, c, d_epsilon

    def _cacheable(self):
        """True when ``(G, c, d_epsilon)`` are deterministic functions of the
        weights, so reusing them within one forward pass changes nothing.

        False for ``disturb_mode`` ``'fixed'``/``'device'``, whose stuck mask is
        re-rolled on every call, and for un-frozen stochastic PF, whose
        device-to-device residual is re-drawn on every call: in both cases the
        per-call randomness is part of the model's semantics.  ``'device_fixed'``
        and ``pf_frozen_variability`` sample once and cache, which is exactly the
        per-seed frozen realisation the retention study relies on, so they are
        cacheable (and the frozen residual is drawn by the call that fills this
        cache, never skipped)."""
        pf_ok = (not self.nonlinear) or (not self.pf_stochastic) or (
            self.pf_frozen_variability and self._pf_residual is not None)
        grid_ok = (not self.disturb_conductance) or self.disturb_mode == "device_fixed"
        return pf_ok and grid_ok

    @contextlib.contextmanager
    def hold_conductance(self):
        """Let the conductance/PF cache live across the calls made inside this
        block, then drop it.  A model wraps its timestep loop in this, so one
        forward pass derives ``(G, c, d_epsilon)`` once instead of ``T`` times; the
        cache cannot outlive the forward pass, so no autograd node is ever reused
        across ``backward()`` calls and no weight update can be missed."""
        prev, self._grid_held = self._grid_held, True
        try:
            yield
        finally:
            self._grid_held = prev
            self._grid_cache = None

    def _pf_params(self, G_b):
        """Per-synapse PF parameters ``(c, d_epsilon)`` for the conductance grid
        ``G_b`` of shape ``(1, size_in+1, 2*size_out)``.  With
        ``pf_frozen_variability`` the device-to-device residual is drawn on the
        first forward and cached, so it is a fixed property of this model instance
        (and differs across seeds, which seed the RNG before construction)."""
        if self.pf_frozen_variability and self.pf_stochastic:
            # Sample the device-to-device residual once (on first forward, when
            # G's broadcast shape is known) and reuse it thereafter.
            c, d_epsilon, res = sample_PooleFrenkel_parameters_torch(
                G_b,
                self.pf_slopes,
                self.pf_intercepts,
                self.pf_covariance,
                stochastic=True,
                cholesky_factor=self._pf_chol,
                residual=self._pf_residual,
                return_residual=True,
            )
            if self._pf_residual is None:
                self._pf_residual = res.detach()
        else:
            c, d_epsilon = sample_PooleFrenkel_parameters_torch(
                G_b,
                self.pf_slopes,
                self.pf_intercepts,
                self.pf_covariance,
                stochastic=self.pf_stochastic,
                cholesky_factor=self._pf_chol,
            )
        return c, d_epsilon

    def _one_value_outputs(self, x, c, d_epsilon, k_I):
        """Fast path for an input whose drive takes at most one distinct non-zero
        value -- the spiking case, and the case of every binary event cache after
        the frame encoding (``10*log1p(x)/log(256)`` maps ``{0, 1}`` to
        ``{0, 1.25}``).

        ``PF(0) = 0`` exactly, so with ``x`` in ``{0, v}`` the per-synapse current
        is ``mask * PF(k_V v)``: the exp/sqrt runs once over the ``(size_in+1,
        2*size_out)`` conductance grid and the sum over synapses becomes a single
        masked matmul, instead of an exp/sqrt over ``(batch, size_in+1,
        2*size_out)``.  Returns ``None`` (fall through to the full PF map) when the
        input is not one-valued.  The bias column is handled separately because it
        is a different drive (exactly 1) from the data columns.

        Not bit-exact: the sum over synapses becomes a BLAS reduction, so the result
        differs from the elementwise path by float reduction order (the shipped
        convolutional fast path carries the same caveat).  It is the same map, not
        an approximation: in float64 the two agree to 2.8e-14 absolute on an output
        of scale 82 (3.5e-16 relative) and their gradients to 3.7e-11 on a gradient
        of scale 1.9e+02 (2e-13 relative).  In the production float32, on a cap-shd
        training batch: layer output 7.6e-06 absolute on scale 110 (6.9e-08
        relative), output spike train and loss bit-identical, weight gradients
        ||dg||/||g|| = 1.4e-04 (the 1e-07 forward difference amplified through 50
        steps of bptt).  Because training is chaotic in a perturbation that size,
        the trained accuracy of a cell moves by <= 1 pp; state that tolerance rather
        than claiming reproduction of an earlier run's digits.

        Skipped when ``x`` requires grad: the true map's derivative in ``x`` is the
        PF tangent slope, which a masked matmul (a secant) would not reproduce, so
        the fast path is confined to inputs that need no gradient -- the data-fed
        first layer, which is where the cost is.
        """
        if x.requires_grad:
            return None
        xin, xb = x[:, :-1], x[:, -1:]
        v_in, ok_in = single_nonzero_value(xin)
        v_b, ok_b = single_nonzero_value(xb)
        if not (ok_in and ok_b):
            return None
        acc = None
        if v_in is not None:
            I_in = compute_PooleFrenkel_current_torch(
                self.k_V * v_in, c[..., :-1, :], d_epsilon[..., :-1, :]
            ).reshape(xin.shape[1], -1)
            acc = (xin != 0).to(I_in.dtype) @ I_in
        if v_b is not None:
            I_bias = compute_PooleFrenkel_current_torch(
                self.k_V * v_b, c[..., -1:, :], d_epsilon[..., -1:, :]
            ).reshape(1, -1)
            contrib = (xb != 0).to(I_bias.dtype) @ I_bias
            acc = contrib if acc is None else acc + contrib
        if acc is None:                      # Every drive is zero: no current at all
            acc = torch.zeros(x.shape[0], c.shape[-1], dtype=x.dtype, device=x.device)
        return (acc[:, 0::2] - acc[:, 1::2]) / k_I


class MemristiveConv2d(nn.Module):
    """
    Custom memristive 2D convolutional layer.
    This layer simulates the behavior of memristors, optionally applying
    disturbances and non-ideal effects based on the provided configuration.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        memristive_config=None,
    ):
        """
        Initializes the memristive convolutional layer.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = self._to_tuple(kernel_size)
        self.stride = self._to_tuple(stride)
        self.padding = self._to_tuple(padding)

        # Load configuration
        self.ideal = memristive_config.get("ideal", True)
        self.disturb_conductance = memristive_config.get("disturb_conductance", False)
        self.disturb_mode = memristive_config.get("disturb_mode", "fixed")
        self.disturbance_probability = memristive_config.get(
            "disturbance_probability", 0.1
        )
        self.disturbance_sigma_g = memristive_config.get("disturbance_sigma_g", 0.5)
        # Stuck-fault polarity for 'device_fixed' (see effects.sample_device_fault):
        # 'split' (symmetric), 'off' (dead synapses) or 'on' (saturated synapses).
        self.disturbance_stuck_polarity = memristive_config.get(
            "disturbance_stuck_polarity", "split"
        )
        self._device_fault = None
        self.homeostasis_dropout = memristive_config.get("homeostasis_dropout", False)

        # Initialize weights and biases
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, *self.kernel_size)
        )
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        stdv = 1 / np.sqrt(in_channels * np.prod(self.kernel_size))
        nn.init.normal_(self.weight, mean=0, std=stdv)
        nn.init.constant_(self.bias, 0)

        # Load non-ideal parameters from config
        self.G_off = memristive_config["G_off"]
        self.G_on = memristive_config["G_on"]
        self.R = memristive_config["R"]
        self.c = memristive_config["c"]
        self.d_epsilon = memristive_config["d_epsilon"]
        self.k_V = memristive_config["k_V"]

        # Poole-Frenkel nonlinear forward map for the convolution (beyond Joksas et al.,
        # who applied PF to dense layers only). A conv kernel weight is one physical
        # device reused across every spatial position, so the stuck-fault mask and the
        # PF device-to-device residual are sampled once over the (K, 2*out_channels)
        # conductance grid and broadcast over batch and space.
        self.nonlinear = memristive_config.get("nonlinear", False)
        self.pf_slopes = memristive_config.get("pf_slopes")
        self.pf_intercepts = memristive_config.get("pf_intercepts")
        self.pf_covariance = memristive_config.get("pf_covariance")
        self.pf_stochastic = memristive_config.get("pf_stochastic", True)
        if self.nonlinear and (
            self.pf_slopes is None
            or self.pf_intercepts is None
            or self.pf_covariance is None
        ):
            raise ValueError(
                "nonlinear=True requires 'pf_slopes', 'pf_intercepts' and "
                "'pf_covariance' in memristive_config (see "
                "compute_PooleFrenkel_regression_parameters)."
            )
        self._pf_chol = (
            cholesky_factor_from_covariance(self.pf_covariance)
            if (self.nonlinear and self.pf_stochastic)
            else None
        )
        self.pf_frozen_variability = memristive_config.get(
            "pf_frozen_variability", False
        )
        self._pf_residual = None
        # Per-forward-pass cache of (G, k_I, c, d_epsilon); see hold_conductance.
        self._grid_cache = None
        self._grid_held = False
        # Memory bounding for the (B, L, K, 2*out) PF current tensor (the slow im2col
        # path): chunk over spatial L; pf_checkpoint bounds the backward peak.
        self.pf_chunk_L = memristive_config.get("pf_chunk_L", None)
        self.pf_checkpoint = memristive_config.get("pf_checkpoint", False)

    def _to_tuple(self, value):
        """Ensures kernel size and padding are tuples."""
        return value if isinstance(value, tuple) else (value, value)

    def forward(self, x):
        """
        Forward pass for the memristive convolutional layer.

        Args:
        - x (Tensor): Input tensor of shape (batch_size, in_channels, height, width).

        Returns:
        - Tensor: Output tensor (batch_size, out_channels, new_height, new_width).
        """
        if self.ideal:
            return nn.functional.conv2d(
                x, self.weight, self.bias, self.stride, self.padding
            )
        # Both the linear-memristive and PF-nonlinear paths go through the same im2col
        # current-accumulation pipeline; only the per-element current model differs.
        return self._memristive_conv(x)


    def _pf_gamma(self):
        """Cached PF superlinearity correction; 1.0 when the linear map is in use."""
        if not getattr(self, "nonlinear", False):
            return 1.0
        g = getattr(self, "_pf_gamma_cached", None)
        if g is None:
            g = pf_superlinearity(self.c, self.d_epsilon, self.R, self.k_V)
            self._pf_gamma_cached = g
        return g

    def _conductance_grid(self, device):
        """Map the kernel to the interleaved pos/neg conductance grid and apply the
        sampled-once stuck-fault realisation. Returns ``(G, k_I)`` with ``G`` of shape
        ``(K, 2*out_channels)`` (K = in_channels*kh*kw), mirroring the dense layer.
        Gradient flows through ``self.weight``."""
        Cout = self.out_channels
        K = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        Wmat = self.weight.reshape(Cout, K).t()            # (K, Cout)
        # Max over the kernel only (bias added additively in output units), so a conv
        # weight and a dense weight of equal value see identical device physics and the
        # 1x1-conv == dense identity is exact.
        max_w = torch.max(torch.abs(self.weight))
        k_G = (self.G_on - self.G_off) / max_w
        k_I = self.k_V * k_G
        G_eff = k_G * Wmat
        zero = torch.tensor(0.0, device=device)
        G_pos = self.G_off + torch.maximum(G_eff, zero)
        G_neg = self.G_off - torch.minimum(G_eff, zero)
        G = torch.cat((G_pos[:, :, None], G_neg[:, :, None]), dim=-1).reshape(
            K, 2 * Cout
        )

        if self.disturb_conductance:
            if self.disturb_mode == "fixed":
                G, _mask = disturb_conductance_fixed(
                    G, self.G_on, true_probability=self.disturbance_probability
                )
            elif self.disturb_mode == "device":
                G = disturb_conductance_device(
                    G, self.G_on, self.G_off,
                    true_probability=self.disturbance_probability,
                )
            elif self.disturb_mode == "device_fixed":
                if self._device_fault is None:
                    self._device_fault = sample_device_fault(
                        G.shape, self.G_on, self.G_off,
                        true_probability=self.disturbance_probability,
                        sigma_g=self.disturbance_sigma_g, device=G.device,
                        stuck_polarity=self.disturbance_stuck_polarity,
                    )
                G = apply_device_fault(G, self._device_fault)
        return G, k_I

    def _pf_params(self, G):
        """Per-device PF parameters ``(c, d_epsilon)`` sampled once on the static
        ``(1, 1, K, 2*Cout)`` grid; frozen residual cached so later forwards reproduce
        it (the mean still carries gradient through ``G``)."""
        G_b = G[None, None, :, :]
        if self.pf_frozen_variability and self.pf_stochastic:
            c, d_epsilon, res = sample_PooleFrenkel_parameters_torch(
                G_b, self.pf_slopes, self.pf_intercepts, self.pf_covariance,
                stochastic=True, cholesky_factor=self._pf_chol,
                residual=self._pf_residual, return_residual=True,
            )
            if self._pf_residual is None:
                self._pf_residual = res.detach()
        else:
            c, d_epsilon = sample_PooleFrenkel_parameters_torch(
                G_b, self.pf_slopes, self.pf_intercepts, self.pf_covariance,
                stochastic=self.pf_stochastic, cholesky_factor=self._pf_chol,
            )
        return c, d_epsilon

    def _grid_and_params(self, device):
        """``(G, k_I, c, d_epsilon)`` for the current kernel, reusing the value
        computed earlier in the same :meth:`hold_conductance` scope -- a
        spatiotemporal model calls this layer once per frame, and the grid and the
        PF regression depend only on the kernel.  See
        :meth:`MemristiveLinearLayer._grid_and_params` for the safety argument."""
        if self._grid_cache is not None:
            return self._grid_cache
        G, k_I = self._conductance_grid(device)
        c = d_epsilon = None
        if self.nonlinear:
            c, d_epsilon = self._pf_params(G)
        if self._grid_held and self._cacheable():
            self._grid_cache = (G, k_I, c, d_epsilon)
        return G, k_I, c, d_epsilon

    def _cacheable(self):
        """See :meth:`MemristiveLinearLayer._cacheable`."""
        pf_ok = (not self.nonlinear) or (not self.pf_stochastic) or (
            self.pf_frozen_variability and self._pf_residual is not None)
        grid_ok = (not self.disturb_conductance) or self.disturb_mode == "device_fixed"
        return pf_ok and grid_ok

    @contextlib.contextmanager
    def hold_conductance(self):
        """See :meth:`MemristiveLinearLayer.hold_conductance`."""
        prev, self._grid_held = self._grid_held, True
        try:
            yield
        finally:
            self._grid_held = prev
            self._grid_cache = None

    def _current_tile(self, V_tile, G, c, d_epsilon, k_I):
        """Per-spatial-tile current over (B, t, K, 2*Cout), summed over K, pos-neg, /k_I."""
        if self.nonlinear:
            I_ind = compute_PooleFrenkel_current_torch(V_tile, c, d_epsilon)
        else:
            I_ind = V_tile * G[None, None, :, :]
        I = torch.sum(I_ind, dim=2)
        return (I[..., 0::2] - I[..., 1::2]) / k_I

    def _memristive_conv(self, x):
        B = x.shape[0]
        Cout = self.out_channels
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        oh = (x.shape[2] + 2 * ph - kh) // sh + 1
        ow = (x.shape[3] + 2 * pw - kw) // sw + 1

        G, k_I, c, d_epsilon = self._grid_and_params(x.device)   # G: (K, 2*Cout)
        if self.nonlinear:
            # Binary-spike fast path. When the input is a spike train (every element 0
            # Or 1 -- MCSNN conv2 fed by a LIF spike output), PF(k_V*0)=0 and
            # PF(k_V*1)=I_on, so the per-synapse current folds into a fixed effective
            # kernel and the whole conv becomes a single F.conv2d: the exp/sqrt runs once
            # over (K,2*Cout) instead of over (B,L,K,2*Cout). Measured ~19x faster than
            # the im2col path at conv2 scale. Gradient flows through I_on->(c,d_eps)->G
            # ->weight. The runtime guard must fall through to full PF whenever the
            # homeostasis regulariser has gated the input to continuous (0,1] values --
            # Those are exactly the timesteps the homeostasis study measures.
            #
            # Generalised to "at most one distinct non-zero value v": conv1 is fed the
            # encoded event frames, and the encoding 10*log1p(x)/log(256) maps a binary
            # event cache to {0, 1.25} exactly (log(2)/log(256) = 1/8), so conv1 missed
            # this path by a scale factor alone -- measured 22-29x per stimulus frame.
            # The input is not rescaled to {0, 1} (that would cut the drive the network
            # sees by 1.25x, which the PF map turns into a different current and a
            # different trained network); the drive stays as encoded and it is the guard
            # that is relaxed. For v != 1 the effective kernel is evaluated at k_V*v and
            # convolved with the 0/1 mask, which needs no gradient in x -- so that
            # branch is taken only when x requires none. v == 1 (and the all-zero blank)
            # keep the shipped branch exactly, bit-for-bit.
            v, one_valued = single_nonzero_value(x)
            unit_drive = v is None or bool(v == 1)
            if one_valued and (unit_drive or not x.requires_grad):
                K = G.shape[0]
                drive = x if unit_drive else (x != 0).to(x.dtype)
                k_V_full = torch.full((1, 1, K, 2 * Cout), self.k_V,
                                      device=x.device, dtype=x.dtype)
                if not unit_drive:
                    k_V_full = k_V_full * v
                I_on = compute_PooleFrenkel_current_torch(
                    k_V_full, c, d_epsilon).reshape(K, 2 * Cout)
                W_eff = (I_on[:, 0::2] - I_on[:, 1::2]) / k_I       # (K, Cout)
                W_eff_kernel = W_eff.t().reshape(Cout, self.in_channels, kh, kw)
                out = nn.functional.conv2d(
                    drive, W_eff_kernel, None, self.stride, self.padding)
                return out + self.bias.view(1, Cout, 1, 1)

        # Im2col full-PF path: input patches (B, K, L), L = oh*ow output positions.
        patches = nn.functional.unfold(
            x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding
        )
        V = self.k_V * patches                             # (B, K, L)
        L = V.shape[-1]

        Lc = self.pf_chunk_L or L
        outs = []
        for s in range(0, L, Lc):
            V_tile = V[:, :, s:s + Lc].permute(0, 2, 1).unsqueeze(-1)  # (B, t, K, 1)
            if self.pf_checkpoint and self.training and self.nonlinear:
                tile = torch.utils.checkpoint.checkpoint(
                    self._current_tile, V_tile, G, c, d_epsilon, k_I,
                    use_reentrant=False,
                )
            else:
                tile = self._current_tile(V_tile, G, c, d_epsilon, k_I)
            outs.append(tile)
        y_cols = torch.cat(outs, dim=1)                    # (B, L, Cout)

        out = y_cols.permute(0, 2, 1).reshape(B, Cout, oh, ow)
        return out + self.bias.view(1, Cout, 1, 1)


class HomeostaticRegulariser(nn.Module):
    r"""Firing-rate-dependent homeostatic regulariser, declared as ``homeo``.

    Modulates the effective conductance of a presynaptic line as a smooth,
    differentiable sigmoidal function of its firing rate ``r_in`` measured over a
    sliding window:

    .. math::
        \frac{G_\mathrm{eff}}{G_\mathrm{max}} = \frac{1}{1 + (r_\mathrm{in}/r_\mathrm{th})^{n}}

    Applied as a multiplicative gate on the presynaptic spike train. The gate is
    ~1 for ``r_in << r_th`` (normal regime untouched) and decays as
    ``r_in ** -n`` for ``r_in >> r_th`` (hyperactive lines suppressed). It is
    row-local (depends only on the presynaptic line, no postsynaptic feedback) and
    differentiable in ``r_in``, ``r_th`` and ``n``, so it composes with
    surrogate-gradient bptt and admits gradient-based hyperparameter tuning.

    This replaces the binary, non-differentiable :class:`HomeostasisDropout`,
    which is retained only for backward compatibility.

    Args:
        r_th (float): Firing-rate threshold at which depression begins, expressed
            as a fraction of time steps spiked in the window (``[0, 1]``).
        n (float): Sharpness exponent of the sigmoidal transition. Defaults to the
            parameter-free derived value ``n=1`` (single screening state, the steady
            state of the fill-emission trap balance); ``n>1`` is a
            cascade-sharpened probe, not the grounded default.
    """

    def __init__(self, r_th=0.8, n=1.0):
        super().__init__()
        self.r_th = r_th
        self.n = n

    def gate(self, spk_window):
        """Per-neuron conductance gate in ``(0, 1]`` from a window of spikes.

        Args:
        - spk_window (Tensor): Recent presynaptic spikes, shape
          ``(window, batch, *features)``.

        Returns:
        - Tensor: Gate of shape ``(batch, *features)``.
        """
        r_in = spk_window.mean(dim=0)
        ratio = torch.clamp(r_in / self.r_th, min=0.0)
        return 1.0 / (1.0 + ratio.pow(self.n))

    def forward(self, spk_window):
        """Scale the current-step spikes by the windowed homeostatic gate.

        Args:
        - spk_window (Tensor): Recent presynaptic spikes, shape
          ``(window, batch, *features)``; the last entry is the current step.

        Returns:
        - Tensor: Gated current-step spikes, shape ``(batch, *features)``.
        """
        return spk_window[-1] * self.gate(spk_window)


class HomeostasisDropout(nn.Module):
    def __init__(self):
        """
        A custom layer that drops the spike output if it has been spiking continuously
        over all time steps (across the entire sequence).

        Legacy binary mechanism, retained for backward compatibility. The
        firing-rate-dependent :class:`HomeostaticRegulariser` implements the
        ``homeo`` form and is the default in the models.
        """
        super(HomeostasisDropout, self).__init__()

    def forward(self, spk_rec):
        """
        Forward pass that checks if the spikes are repeated across all time steps
        and sets those to zero if they are continuously '1' over the entire sequence.

        Args:
        - spk_rec: A tensor containing the spikes over time (num_steps, batch_size, num_features).

        Returns:
        - A tensor with the spikes set to zero if they were '1' continuously across the entire sequence.
        """

        # The shape of spk_rec is (num_steps, batch_size, num_features)
        num_steps, batch_size, *feature_dims = spk_rec.shape

        # Check for continuous spikes across all time steps
        # compare each time step with the next one to find continuous sequences of 1s
        continuous_spikes = (spk_rec[1:] == 1) & (
            spk_rec[:-1] == 1
        )  # Shape: (num_steps-1, batch_size, num_features)

        # We want to drop the spikes that were continuous across all time steps
        # the spike is dropped if it was '1' in all steps
        drop_mask = torch.cat(
            [
                torch.zeros(1, batch_size, *feature_dims, device=spk_rec.device),
                continuous_spikes,
            ],
            dim=0,
        )

        # Drop the spikes that were continuous across all time steps by applying the drop mask
        spk_rec = spk_rec * (1 - drop_mask).float()

        # Return only the latest step after applying the drop mask
        return spk_rec[-1]  # Select the last step in the sequence
