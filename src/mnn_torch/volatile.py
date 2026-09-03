r"""The volatile synaptic state: the measured relaxation, as a kernel a network can carry.

The stretched exponential fitted to the measured ITO relaxation, its expansion into a finite set of
exponential modes, and the synapse that holds one such state per input row -- dense first, then the
convolutional form.

Measured current transients as a reusable device kernel.

What this is for.  This module is the only place a measured relaxation enters the network.
It treats the relaxation as what it physically is -- a property of the device, usable as a
stateful (volatile) synapse -- and never as a neuron membrane.  Putting it in a membrane
instead would conflate two different quantities: the fit reports the KWW *scale*
parameter :math:`\tau`, whereas a membrane time constant is a *mean lifetime*

.. math::  \langle t\rangle = \frac{\tau}{\beta}\,\Gamma(1/\beta),

Which for the measured exponents differs from :math:`\tau` by up to 3.8x.  The LIF
membranes elsewhere in the package are ordinary configured leaks in timesteps and carry no
measurement.

The primitive.  A stretched (Kohlrausch/KWW) relaxation is not a one-step recurrence, so it
is expanded into k positive exponential modes

.. math::  q_t = \sum_i w_i z_{i,t}, \qquad z_{i,t+1} = e^{-\Delta t/\tau_i} z_{i,t} + u_t,

Which is a recurrence and therefore usable inside a training loop.  ``beta = 1`` reduces to a
single mode exactly, because the mode grid is constructed to contain ``tau`` itself -- that
exact reduction is the control that validates the kernel.

Do not size the kernel by R^2.  ``k=4`` on the wide ``(-3.0, 1.5)`` grid fits the nnls target at
R^2 = 0.9976, yet at ``tau=16.033, beta=0.6225`` it over-predicts the exact KWW by **10.2x**
at the far end of the 226 s measurement window (k=6: 3.17x), because R^2 on a log grid is
dominated by the early decade and a mode placed at ``tau*10^1.5 = 507 s`` is barely
constrained.  The defaults here are therefore ``k=12, span_decades=(-1.5, 1.15),
tmax_tau=21``, which holds the worst in-window error to **1.019x** and lifts the corpus-wide
held-out kernel count from **1/124** to **13/124**.  That is not a clean validation of the
reference profile: the held-out test supplies its floor from the full-trace tail and therefore
leaks (see :data:`ITO_REFERENCE`).

Composition.  The device current is the static conduction plus the decaying trace,

.. math::  I(t) = I_\mathrm{static}(V, G) + A(V, G)\, q(t; V),

Which is the fitted form (``itoleak``) with the floor replaced by the
Poole-Frenkel map of :func:`mnn_torch.devices.compute_PooleFrenkel_current_torch`.  Gold
transients rise at low bias and decay at high bias (measured: rise 0.8-1.2 V, flat
1.4-1.5 V, decay 1.7-1.8 V), so ``polarity`` selects ``A*q`` or ``A*(1-q)`` and the same
kernel serves both datasets.

QC gates.  R^2 alone is not sufficient and empirically passes non-physical fits:
``beta <= 1`` (dispersive multiple trapping requires E_0 >= k_B T; measured violations up to
1.71), ``I_0 >= 0`` (a floor is a current magnitude; measured violations down to -1.8e-6),
and ``window >= min_window_tau * tau`` (two runs refit to tau = 692 s and 1.07e9 s at
equal-or-better R^2 than their reported 16.4 s and 10.9 s).

But ``window >= 2 tau`` is not an identifiability criterion -- Measured too weak by ~4x.
Truncating the nine reference traces, win/tau = 4.6 already shifts tau -18.6% and beta +41%,
and win/tau = 3.2 shifts them -40.8% and +73.8% (past beta = 1, i.e. unphysical); the fitted
parameter CIs do not detect any of it (rel. sd of tau stays 2-5% at every bin).  Holding beta
within 5% needs win/tau >~ 12.  So ``beta <= 1`` is in practice the window gate wearing a
physics label -- But that conclusion comes from the truncation above, not from the failure
tallies, which do not support it: over the 124 rows ``beta>1`` fires **25** times and
``window<2 tau`` **22** times, and as the sole physical reason it is **11 versus 11**.  The
old "25 versus only 1" compared reasons counted anywhere against reasons counted alone.  The
``min_window_tau=2.0`` default is kept only because the published census was computed with it;
treat a pass as "not grossly truncated", not as "identifiable".
"""
from __future__ import annotations


# ============================================================================
# The kernel and the dense volatile synapse
# ============================================================================

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["TransientProfile", "fit_kww", "kohlrausch_modes", "KohlrauschTrace",
]


# ==========================================================================
# Profile
# ==========================================================================
@dataclass(frozen=True)
class TransientProfile:
    """One measured relaxation, with the provenance needed to defend it.

    ``tau_kww`` is the KWW scale parameter, deliberately not called a time constant;
    :attr:`mean_lifetime` is the quantity a membrane model would need.  ``bias_regime``
    separates near-zero-bias from held-bias fits because the ``eq:floorrate`` correction
    ``tau_0 = tau_hb/(1-rho)`` does real work under bias and adds pure fit noise at
    near-zero bias, where ``f -> 0`` already (measured: applying it at 1 mV turns 4.32 s
    into 7.9 s through an unreliable rho).
    """

    tau_kww: float
    beta: float
    amplitude: float          # A
    floor: float              # I_0  (== I_static in the composed model)
    v_read: float             # Volts
    polarity: str             # "decay" | "rise"
    r2: float
    n_samples: int
    window_s: float
    source: str
    bias_regime: str          # "near_zero" | "held"
    qc_pass: bool
    qc_reasons: tuple = field(default_factory=tuple)

    @property
    def mean_lifetime(self) -> float:
        r"""$\langle t\rangle = (\tau/\beta)\Gamma(1/\beta)$ -- not ``tau_kww``."""
        return (self.tau_kww / self.beta) * math.gamma(1.0 / self.beta)

    @property
    def rho(self) -> float:
        """Floor ratio ``I_0/(A+I_0)`` = ``f/(f+g)`` of ``eq:floorrate``."""
        d = self.amplitude + self.floor
        return float(self.floor / d) if d != 0 else float("nan")

    @property
    def emission_rate(self) -> float:
        """``g = (1-rho)/tau_hb`` -- the field-free emission rate of ``eq:taufree``."""
        return (1.0 - self.rho) / self.tau_kww

    def tau_field_free(self) -> float:
        """``eq:taufree``.  Identity at near-zero bias, where the correction is noise."""
        if self.bias_regime == "near_zero":
            return self.tau_kww
        return self.tau_kww / (1.0 - self.rho)

    def summary(self) -> str:
        f = "PASS" if self.qc_pass else "FAIL(" + ",".join(self.qc_reasons) + ")"
        return (f"{self.source:<26s} V={self.v_read*1e3:7.2f}mV {self.polarity:<5s} "
                f"tau={self.tau_kww:10.4g}s beta={self.beta:6.3f} <t>={self.mean_lifetime:10.4g}s "
                f"rho={self.rho:7.4f} R2={self.r2:7.4f} win={self.window_s:8.2f}s {f}")


# ==========================================================================
# Fitting
# ==========================================================================
def fit_kww(t, I, polarity="auto", min_window_tau=2.0, beta_max=1.0,
            require_positive_floor=True, floor_fixed=None):
    """Fit ``I = floor + A*q`` (decay) or ``floor + A*(1-q)`` (rise), with physical gates.

    Returns ``(params, r2, qc_pass, reasons, polarity)`` where ``params`` is
    ``(A, tau, beta, floor, sign)``.  Gates are applied after fitting so a rejected fit
    still reports its numbers -- silently dropping them is how unidentifiable fits survive.

    The trace is fitted in magnitude (``sign*I``, ``sign`` taken from the median current),
    because the trap population relaxes regardless of the polarity of the sensing bias.
    Without this a negative-bias trace fits a negative floor and is rejected by the
    ``floor<0`` gate -- which would silently discard every held-bias measurement.

    ``floor_fixed`` pins the settled current instead of fitting it.  The floor is an
    asymptote a truncated window never reaches, so it is the unidentifiable parameter in
    a held-out test; supplying it from the tail of the full trace treats it as the
    separate settled-current measurement it physically is, and validates only kinetics.
    measured: at the split the model is still 3.3-4.1% of a above a floor that is 4.9-5.8% of
    A, so a floor taken from the train half instead is biased +65% to +94%.  Be honest about
    what this costs: in a first-half/second-half protocol a full-trace tail floor leaks the end
    of the held-out half into the fit, so such a result is "kinetics validated given an
    independently measured settled current", not a clean held-out test.
    """
    from scipy.optimize import curve_fit

    t = np.asarray(t, float)
    I = np.asarray(I, float)
    m = np.isfinite(t) & np.isfinite(I)
    t, I = t[m], I[m]
    if t.size < 12:
        return None, float("nan"), False, ("too_few_samples",), polarity

    sign = 1.0 if np.nanmedian(I) >= 0 else -1.0
    I = sign * I

    if polarity == "auto":
        i0 = np.interp(min(1.0, t[-1] * 0.1), t, np.abs(I))
        polarity = "rise" if abs(I[-1]) > 1.2 * i0 else "decay"

    def decay(tt, A, tau, beta, fl):
        return fl + A * np.exp(-np.power(np.clip(tt / tau, 1e-12, None), beta))

    def rise(tt, A, tau, beta, fl):
        return fl + A * (1.0 - np.exp(-np.power(np.clip(tt / tau, 1e-12, None), beta)))

    fn = rise if polarity == "rise" else decay
    span = float(abs(I[-1] - I[0])) or float(abs(I).max()) or 1.0
    p0 = [span, max(t[-1] / 4.0, 1e-6), 0.7, float(I[0] if polarity == "rise" else I[-1])]
    if floor_fixed is not None:
        fl0 = float(sign * floor_fixed)
        fn3, p0 = (lambda tt, A, tau, beta: fn(tt, A, tau, beta, fl0)), p0[:3]
    else:
        fn3 = None
    try:
        p, _ = curve_fit(fn3 or fn, t, I, p0=p0, maxfev=40000)
    except Exception as exc:                                   # Pragma: no cover
        return None, float("nan"), False, (f"fit_failed:{type(exc).__name__}",), polarity
    if fn3 is not None:
        p = list(p) + [fl0]

    resid = I - fn(t, *p)
    denom = np.sum((I - I.mean()) ** 2)
    r2 = float(1.0 - np.sum(resid ** 2) / denom) if denom > 0 else float("nan")

    A, tau, beta, floor = (float(x) for x in p)
    window = float(t[-1] - t[0])
    reasons = []
    if not np.isfinite(r2) or r2 < 0.80:
        reasons.append("r2<0.80")
    if beta > beta_max:
        reasons.append(f"beta>{beta_max:g}")
    if beta <= 0:
        reasons.append("beta<=0")
    if require_positive_floor and floor < 0:
        reasons.append("floor<0")
    if not (tau > 0):
        reasons.append("tau<=0")
    elif window < min_window_tau * tau:
        reasons.append(f"window<{min_window_tau:g}tau")
    return (A, tau, beta, floor, sign), r2, (not reasons), tuple(reasons), polarity


# ==========================================================================
# Kernel
# ==========================================================================
def kohlrausch_modes(tau, beta, k=12, span_decades=(-1.5, 1.15), n_grid=400, tmax_tau=21.0):
    """``k`` positive modes with ``q(t) = sum w_i exp(-t/tau_i) ~= exp[-(t/tau)^beta]``.

    ``tau`` is forced into the mode grid, so ``beta == 1`` collapses onto a single mode and
    reproduces the single exponential exactly -- the control that validates the kernel.
    Weights come from non-negative least squares, so every mode is a decaying positive
    contribution and the trace can never grow of its own accord.

    The defaults are the measured ones.  The coarse-and-wide alternative ``k=4,
    (-3.0, 1.5), tmax_tau=8`` breaks the reference profile's own held-out criterion: at those
    values only **1 of 124** ITO transients survive :func:`holdout_validate` and the nine
    reference runs score ``r2_kernel_out`` of **-2.65 to -13.90**, recovering to **13 of 124**
    and **+0.14 to +0.73** at ``k=12, (-1.5, 1.15), tmax_tau=21``.  The mechanism is a mode at
    ``tau*10^1.5 = 507 s``, 2.2x beyond the 226 s measurement window and left unconstrained by
    a grid that stops at ``8 tau = 128 s``: worst in-window excess over the exact KWW at
    ``tau=16.033, beta=0.6225`` is **10.2x** (k=4) and **3.17x** (k=6) against **1.019x** here.
    caveat: the clamped span is a mitigation, not a cure -- ``tau*10^1.15 = 226.5 s`` still
    puts the longest mode at the window edge (inside the window for only 3 of the nine
    reference traces), and the nnls target grid runs past every window.  Two grid ends, both
    real: the rounded default ``tmax_tau=21`` used here ends at ``21 tau = 337 s``, while the
    benchmark scales ``tmax_tau = 1.5*226/16.033 = 21.14`` and so ends at **339 s** -- 339 s is
    the figure to quote for the reported runs, 337 s only for this rounded default.
    """
    from scipy.optimize import nnls

    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"kohlrausch_modes: tau must be finite and positive, got {tau}")
    beta = float(np.clip(beta, 1e-3, 1.0))
    exps = np.linspace(span_decades[0], span_decades[1], int(k))
    exps[int(np.argmin(np.abs(exps)))] = 0.0          # <- tau itself is a mode
    taus = tau * np.power(10.0, exps)
    tg = np.logspace(np.log10(tau * 1e-3), np.log10(tau * tmax_tau), n_grid)
    basis = np.exp(-tg[:, None] / taus[None, :])
    target = np.exp(-np.power(tg / tau, beta))
    if not (np.all(np.isfinite(basis)) and np.all(np.isfinite(target))):
        raise ValueError("kohlrausch_modes: non-finite basis/target (tau out of range)")
    w, _ = nnls(basis, target)
    approx = basis @ w
    ss = np.sum((target - target.mean()) ** 2)
    r2 = float(1.0 - np.sum((target - approx) ** 2) / ss) if ss > 0 else float("nan")
    return taus, w, r2


class KohlrauschTrace:
    """Stateful KWW trace as ``k`` positive exponential modes.  Device kernel, not a neuron.

    State is threaded explicitly (``q, z = trace(u, z)``) and never stored on the object,
    so batched sequences cannot contaminate one another and a hold phase is an ordinary
    call with zero drive.  ``hold(z, duration)`` advances the state without input, which is
    what a delay period is -- and note that reading it out requires a probe pulse, because
    zero-field trapped charge is not observable without a sensing bias.
    """

    def __init__(self, tau, beta, k=12, dt=1.0, span_decades=(-1.5, 1.15), tmax_tau=21.0):
        """``span_decades``/``tmax_tau`` are forwarded to :func:`kohlrausch_modes`.

        The defaults are not ``k=4, (-3.0, 1.5), tmax_tau=8``, because those values fail the
        reference profile's own held-out criterion:
        **1 of 124** ITO transients survive :func:`holdout_validate` at them and the nine
        reference runs score ``r2_kernel_out`` of **-2.65 to -13.90**, versus **13 of 124** and
        **+0.14 to +0.73** at ``k=12, (-1.5, 1.15), tmax_tau=21``.  Mechanism: ``(-3.0, 1.5)``
        places a mode at ``tau*10^1.5 = 507 s``, 2.2x beyond the 226 s measurement window, and
        ``tmax_tau=8`` (grid to 128 s) leaves that mode's weight unconstrained over the range a
        long-delay sweep scores.  measured excess of the k-mode kernel over the exact KWW at
        ``tau=16.033, beta=0.6225``: worst factor **10.2x** with the old default k=4 and 3.17x
        with ``k=6, (-3.0, 1.5), tmax_tau=8``, versus **1.019x** at the new defaults.
        This is a mitigation, not a cure: ``tau*10^1.15 = 226.5 s`` leaves the longest mode at
        the window edge, and the nnls grid still runs past the window -- to ``21 tau = 337 s``
        at this rounded default, and to **339 s** at the benchmark's scaled
        ``tmax_tau = 1.5*226/16.033 = 21.14``.  Callers that need the old numbers must now pass
        them explicitly.
        """
        self.tau_kww, self.beta, self.dt, self.k = float(tau), float(beta), float(dt), int(k)
        self.span_decades, self.tmax_tau = tuple(span_decades), float(tmax_tau)
        taus, w, self.mode_r2 = kohlrausch_modes(
            tau, beta, k=k, span_decades=span_decades, tmax_tau=tmax_tau)
        self.mode_taus = taus
        self.weights = w
        s = w.sum()
        self.norm = float(s) if s > 0 else 1.0
        self.decays = np.exp(-self.dt / self.mode_taus)

    @property
    def mean_lifetime(self):
        return (self.tau_kww / self.beta) * math.gamma(1.0 / self.beta)

    def init_state(self, shape, xp=np):
        return xp.zeros(tuple(shape) + (self.k,))

    def step(self, u, z):
        """One timestep.  ``u`` is the drive (e.g. a presynaptic spike), broadcast over modes."""
        z = z * self.decays + np.asarray(u)[..., None]
        q = (z * self.weights).sum(-1) / self.norm
        return q, z

    def hold(self, z, duration):
        """Advance ``duration`` steps with no drive -- a delay period."""
        n = int(round(duration / self.dt))
        return z * np.power(self.decays, n)

    def read(self, z):
        return (z * self.weights).sum(-1) / self.norm


# ==========================================================================
# Loaders
# ==========================================================================


# ==========================================================================
# Stateful (volatile) synapse
# ==========================================================================
class VolatileSynapse:
    r"""Wraps a memristive layer so each synapse carries a measured relaxation.

    .. math::  I_{ij}(t) = I_\mathrm{static}(V_i, G_{ij}) + A(V_i, G_{ij})\, q_i(t)

    ``I_static`` is :func:`mnn_torch.devices.compute_PooleFrenkel_current_torch` evaluated
    per device, and the amplitude is tied to it by the measured floor ratio of
    ``eq:floorrate``, ``A = I_static (1-rho)/rho`` -- so there is no free amplitude.

    Both devices of each pair are kept separate.  The trace multiplies each device's own
    current before the pos/neg subtraction, so a mismatch between the two devices of a pair
    survives into the output.  Applying one trace after subtraction would cancel exactly the
    residual that makes an unsilenced bias row imitate retention.

    State is explicit.  ``out, z = layer(x, z, phase=...)`` and ``z = layer.hold(z, dt)``;
    nothing is stored on the object, so batched sequences cannot contaminate one another.
    ``phase`` records intent and selects the drive voltage: a ``"hold"`` carries no drive,
    and a ``"read"`` needs a probe pulse because zero-field trapped charge is not
    observable without a sensing bias.

    Kinetics are shared across the row (one profile per layer) while ``A`` differs per
    device through ``G``.  Per-device kinetics -- true device-to-device tau -- is the
    natural extension and needs state of shape ``(B, n_in+1, 2*n_out, k)`` instead of
    ``(B, n_in+1, k)``.
    """

    def __init__(self, base_layer, profile, k=12, dt=1.0, rho=None, polarity=None,
                 span_decades=(-1.5, 1.15), tmax_tau=21.0):
        """``k``/``span_decades``/``tmax_tau`` build the :class:`KohlrauschTrace`.

        The defaults are not ``k=4, (-3.0, 1.5), tmax_tau=8``, which fail the
        reference profile's own held-out criterion (**1/124** traces and ``r2_kernel_out``
        **-2.65 to -13.90** on the nine reference runs, against **13/124** and **+0.14 to
        +0.73** here) and over-predict the exact KWW by **10.2x** inside the 226 s measurement
        window at ``tau=16.033, beta=0.6225``, versus **1.019x** at these values.  A network
        run at the old defaults therefore held far more charge at long delay than the device
        does, which inflates exactly the retention a delay sweep measures.  note that even
        here the longest mode sits at ``tau*10^1.15 = 226.5 s``, i.e. at the window edge, so
        any delay beyond ~226 s is extrapolating that mode; ``netbench`` instead scales
        ``tmax_tau = 1.5*max_delay/tau`` so the slow mode is constrained over what it scores.
        """
        self.base = base_layer
        self.profile = profile
        self.trace = KohlrauschTrace(profile.tau_kww, profile.beta, k=k, dt=dt,
                                     span_decades=span_decades, tmax_tau=tmax_tau)
        r = profile.rho if rho is None else float(rho)
        if not (0.0 < r < 1.0):
            raise ValueError(f"rho must be in (0,1) to set A from eq:floorrate; got {r}")
        self.rho = r
        self.gain = (1.0 - r) / r                       # A = I_static * gain
        self.polarity = polarity or profile.polarity
        self.k = int(k)

    # -- state ------------------------------------------------------------
    def n_rows(self):
        return int(self.base.weights.shape[1]) + 1      # + bias row

    def init_state(self, batch, device=None, dtype=None):
        import torch
        return torch.zeros(int(batch), self.n_rows(), self.k,
                           device=device, dtype=dtype or torch.float32)

    def hold(self, z, duration):
        """Advance ``duration`` (seconds) with NO drive -- a delay period."""
        import torch
        n = max(int(round(duration / self.trace.dt)), 0)
        d = torch.as_tensor(self.trace.decays, device=z.device, dtype=z.dtype)
        return z * torch.pow(d, n)

    def read_trace(self, z):
        import torch
        w = torch.as_tensor(self.trace.weights, device=z.device, dtype=z.dtype)
        return (z * w).sum(-1) / self.trace.norm

    # -- forward ----------------------------------------------------------
    def __call__(self, x, z, phase="read", drive=None, gate_bias_row=False,
                 compute_out=True, return_parts=False):
        """``(out, z)``.  ``gate_bias_row=True`` physically disconnects the bias row.

        Measured: with mismatch present, zeroing the digital bias weight leaves a standing
        offset on every output (mean 0.0656, max 0.2321 on N-MNIST fc1), and it is exactly
        0.000000 when the row is gated.  A digital zero is not a gate.

        ``compute_out=False`` returns ``(None, z)`` and skips the conductance grid and the
        Poole-Frenkel map entirely.  This is exact, not an approximation: the trace update
        ``z <- z*dec + u`` contains no weights, so a write/hold step whose output is
        discarded contributes nothing to any gradient.  It is what makes a T=50 write phase
        affordable -- it replaces T evaluations of the ``(B, n_in+1, 2*n_out)`` PF map with
        one at the read.

        ``return_parts=True`` returns ``(out, z, (out_static, out_trace))`` with the pos/neg
        difference taken separately on the static and the trace accumulators before they are
        summed.  Algebraically identical, numerically not: the static parts of a pos/neg pair
        very nearly cancel, so forming ``I_static*(1+gain*q)`` first destroys a small trace
        term in that cancellation.  measured motivation: at ``D = 226 s`` the ``beta=1``
        control has ``gain*q = 1.3e-5``, only 1.1x above ``100*eps32``.
        """
        import torch
        from .devices import compute_PooleFrenkel_current_torch

        dev = x.device
        ones = torch.ones(x.shape[0], 1, device=dev, dtype=x.dtype)
        bias_col = torch.zeros_like(ones) if gate_bias_row else ones
        xin = torch.cat([x, bias_col], dim=1)                      # (B, n_in+1)

        # Trace update: the drive is the row's own input unless overridden
        u = xin if drive is None else drive
        if phase == "hold":
            u = torch.zeros_like(xin)
        dec = torch.as_tensor(self.trace.decays, device=dev, dtype=z.dtype)
        z = z * dec + u.unsqueeze(-1).to(z.dtype)
        if not compute_out:
            return (None, z, (None, None)) if return_parts else (None, z)
        q = self.read_trace(z)                                      # (B, n_in+1)

        G, k_I, c, d_epsilon = self.base._grid_and_params(dev)
        if c is None:                                               # Linear (ideal) rung
            I_dev = (self.base.k_V * xin).unsqueeze(-1) * G.unsqueeze(0)
        else:
            V = (self.base.k_V * xin).unsqueeze(-1)                 # (B, n_in+1, 1)
            I_dev = compute_PooleFrenkel_current_torch(V, c, d_epsilon)
        if I_dev.dim() == 4:                                        # (1,B,r,c) -> (B,r,c)
            I_dev = I_dev.squeeze(0)

        qq = q.unsqueeze(-1).to(I_dev.dtype)
        trace_term = qq if self.polarity == "decay" else (1.0 - qq)
        if return_parts:
            a_s = I_dev.sum(dim=1)                                  # (B, 2*n_out) static
            a_t = (I_dev * (self.gain * trace_term)).sum(dim=1)      #             Trace
            o_s = (a_s[:, 0::2] - a_s[:, 1::2]) / k_I
            o_t = (a_t[:, 0::2] - a_t[:, 1::2]) / k_I
            return o_s + o_t, z, (o_s, o_t)
        I_tot = I_dev * (1.0 + self.gain * trace_term)              # Per device
        acc = I_tot.sum(dim=1)                                      # (B, 2*n_out)
        out = (acc[:, 0::2] - acc[:, 1::2]) / k_I
        return out, z


def holdout_validate(t, I, profile_kwargs=None, split=0.5, k=12,
                     span_decades=(-1.5, 1.15), tmax_tau=21.0):
    """Fit KWW + kernel on the first ``split`` of a trace, score on the held-out remainder.

    Reports in-sample and out-of-sample R^2 for the k-mode kernel, not just the closed-form
    KWW -- the kernel is what a network would actually run, so it is what must generalise.

    The kernel grid is part of what is being tested, so it must not be hard-coded to values
    this test rejects.  measured over the 124-transient corpus: ``k=4,
    (-3.0, 1.5), tmax_tau=8`` passes **1 of 124** and gives the nine reference runs
    ``r2_kernel_out`` of **-2.65 to -13.90**; ``k=12, (-1.5, 1.15), tmax_tau=21`` passes
    **13 of 124** and **+0.14 to +0.73**.  The defaults are the latter.

    Read ``r2_kernel_out`` with care.  On an almost-flat second half it ranks traces by how
    much decay is left rather than by predictive accuracy, so it understates accuracy on the
    best-settled traces; report out-of-sample rmse relative to ``A`` alongside it (for the
    nine reference runs: 0.78-2.49% out-of-sample against a 0.97-1.98% in-sample residual rms,
    i.e. all nine predict the held-out half to within measurement noise).  Note also that
    ``profile_kwargs["floor_fixed"]``, if taken from the tail of the full trace, leaks the end
    of the held-out half into the fit; see :data:`ITO_REFERENCE` for what the leak-free
    variants give.
    """
    t = np.asarray(t, float); I = np.asarray(I, float)
    n = int(len(t) * split)
    if n < 12 or len(t) - n < 6:
        return None
    p, r2_in, ok, why, pol = fit_kww(t[:n], I[:n], **(profile_kwargs or {}))
    if p is None:
        return None
    A, tau, beta, floor, sign = p
    tr = KohlrauschTrace(tau, min(beta, 1.0), k=k, dt=float(np.median(np.diff(t))),
                         span_decades=span_decades, tmax_tau=tmax_tau)
    taus, w = tr.mode_taus, tr.weights

    def kernel_q(tt):
        return (w[None, :] * np.exp(-tt[:, None] / taus[None, :])).sum(1) / tr.norm

    # ``floor``/``A`` come back from fit_kww in magnitude space, so ``I`` must be passed in
    # the same convention (callers pass ``np.abs(I)``); a signed negative-bias trace scored
    # here would fail on the sign alone, not on the kinetics.
    def score(tt, II):
        pred = floor + A * (kernel_q(tt) if pol == "decay" else (1.0 - kernel_q(tt)))
        ss = np.sum((II - II.mean()) ** 2)
        r2 = float(1.0 - np.sum((II - pred) ** 2) / ss) if ss > 0 else float("nan")
        rmse = float(np.sqrt(np.mean((II - pred) ** 2)))
        return r2, (rmse / abs(A) if A else float("nan"))

    r2_in_k, rmse_in = score(t[:n], I[:n])
    r2_out_k, rmse_out = score(t[n:], I[n:])
    # Rmse/A is reported beside R^2 because R^2 on an almost-flat held-out tail measures how
    # much decay is left, not how accurate the prediction is (see the docstring).
    return dict(tau=tau, beta=beta, r2_kww_in=r2_in, r2_kernel_in=r2_in_k,
                r2_kernel_out=r2_out_k, rmse_over_A_in=rmse_in, rmse_over_A_out=rmse_out,
                qc=ok, reasons=why, polarity=pol, n_in=n, n_out=len(t) - n)


# ==========================================================================
# Reference profile
# ==========================================================================
#: The measured ITO relaxation this module builds on.
#:
#: The cohort.  Nine near-zero-bias runs from one session (06-30-2026; runs 545-551, 553, 555),
#: one pad, one protocol.  Windows **223.5-228.5 s** at tau ~ 16 s, so window/tau ~ 14, and
#: ``R^2`` 0.9869-0.9966.  The SDs recorded below are within-session repeat scatter at n=9, not
#: device-to-device spread: there is one coherent replicate block, so between-block variance is
#: not estimable from this corpus.
#:
#: The gates.  :func:`fit_kww` applies physical QC -- ``beta <= 1``, ``floor >= 0``,
#: ``window >= 2 tau`` -- and appends ``r2 < 0.80`` to the same reasons tuple, so a "62 of 124"
#: pass rate is the compound gate and "78 of 124" the physics alone.  Of 124 traces, 123 return
#: parameters and 103 yield a finite ``R^2``; the 20 non-finite ones are current-stress files in
#: which the current is the forced quantity, so its variance is zero and ``R^2`` is undefined by
#: construction rather than failed.  These nine were selected on fit quality (session,
#: span > 150 s, ``R^2 > 0.95``), which is not predictive validation.
#:
#: Window dependence.  ``tau_kww`` is window-dependent -- **16.03 s** fitted over 226 s against
#: **9.49 s** over 30 s -- so it is only comparable between traces at a matched window.  ``beta``
#: is the magnitude-invariant parameter: across the nine the fitted amplitude drifts **1.867x**
#: monotonically while the elasticity ``d ln y / d ln A`` is **+0.0127 [-0.088, +0.114]** for
#: ``beta`` and **+0.0839 [-0.156, +0.324]** for ``tau``, i.e. the exponent is well determined
#: and the time constant is not.
#:
#: Interpretation limits.
#:   * The floor is not identifiable from half a trace.  With it free, 1 of 124 traces survives
#:     corpus-wide and 0 of 34 in the near-zero regime; a floor estimated from the first half is
#:     biased **+65% to +94%**, because the model is still 3.3-4.1% of ``A`` above a floor worth
#:     4.9-5.8% of ``A`` at the split.  Quote the kinetics as validated GIVEN an independently
#:     measured settled current.
#:   * On an almost-flat tail ``R^2`` ranks traces by how much decay is left, not by accuracy,
#:     which is why :func:`holdout_validate` also returns ``rmse_over_A_out``: all nine predict
#:     the held-out half to within measurement noise (out-of-sample **0.78-2.49%** of ``A``
#:     against an in-sample residual of 0.97-1.98%).  Report both.
#:   * No ``tau(V)`` law is supported.  The held-bias ladder is from Jan 2025 and every
#:     near-zero trace from mid-2026, so bias regime is collinear with session and any
#:     difference cannot be attributed to field rather than to ageing; no law fits the ladder
#:     anyway (best ``R^2`` 0.43 for a power law, 0.28 for Poole-Frenkel ``sqrt(V)``).
ITO_REFERENCE = dict(
    # The SDs below are within-session repeat scatter (n=9, one pad, one protocol, one
    # session), not a device-to-device or between-session uncertainty -- see the cv paragraph
    # above: random 9-draws from the near-zero pool give a median tau cv of 43.7%.
    tau_kww=16.033, tau_sd=0.938,          # s   (CV 5.85%; window-dependent: 13.05 s at 60 s)
    beta=0.6225, beta_sd=0.0148,           #     (CV 2.38%; the magnitude-invariant parameter)
    rho=0.0531, rho_sd=0.0032,             #     Floor/(A+floor) -- a separate settled-current
                                           #     Measurement; not identifiable from a half-fit
    mean_lifetime=23.031, mean_lifetime_sd=0.842,   # s -- (tau/beta)*Gamma(1/beta)
    v_read=1e-3, n_runs=9, window_s=226.0,          # Windows 223.5-228.5 s
    window_over_tau=14.1,
    session="06-30-2026", r2_range=(0.9869, 0.9966),
    runs=(545, 546, 547, 548, 549, 550, 551, 553, 555),   # 552 does not exist; 554 R^2=0.8812
)


def ito_reference_profile(k_gate=2.0):
    """The nine-replicate near-zero-bias profile -- one session, one pad, one protocol.

    Prefer this over any single trace, but not because it was predictively validated: it was
    selected on fit quality (session, span > 150 s, ``R^2 > 0.95``), and only 5 of the 9 pass
    :func:`holdout_validate` -- itself an R^2 artefact, since all nine predict the held-out
    half to within measurement noise (out-of-sample rmse/A 0.78-2.49%).  Read the
    :data:`ITO_REFERENCE` provenance comment before quoting any of these numbers, in
    particular that ``tau_kww`` is window-dependent (16.03 s at 226 s, 9.49 s at 30 s) while
    ``beta`` is the magnitude-invariant one.  ``beta = 0.6225`` supersedes the ``0.569`` in
    ``models.py``'s docstring, which came from a field law the ladder does not support.
    """
    r = ITO_REFERENCE
    return TransientProfile(
        tau_kww=r["tau_kww"], beta=r["beta"],
        amplitude=1.0 - r["rho"], floor=r["rho"],   # Normalised: A + I_0 = 1
        v_read=r["v_read"], polarity="decay",
        r2=float(np.mean(r["r2_range"])), n_samples=0, window_s=r["window_s"],
        source=f"ITO_REFERENCE n={r['n_runs']} {r['session']}",
        bias_regime="near_zero", qc_pass=True, qc_reasons=(),
    )


# ============================================================================
# The convolutional volatile synapse
# ============================================================================
# Volatile relaxation on a convolutional memristive layer.
#
# :class:`~mnn_torch.volatile.VolatileSynapse` wraps a dense crossbar. This is the same physics
# on :class:`~mnn_torch.devices.MemristiveConv2d`, which is what an all-layer volatile network
# needs and what the reported single-layer study deliberately never used.
#
# The algebra that makes it cheap. The trapped-charge state is indexed by crossbar row, not by
# crosspoint: the dense equation is
# :math:`I_{ij}(t) = I_\mathrm{static}(V_i, G_{ij}) + A(V_i, G_{ij})\,q_i(t)`, with ``q`` carrying
# only ``i``. Both devices of a pos/neg pair therefore see the same factor, so it survives the
# differential subtraction as a per-row scalar:
#
# .. math::
#     \frac{I^{+}_{io}(1 + g q_i) - I^{-}_{io}(1 + g q_i)}{k_I} = (1 + g q_i)\,W^\mathrm{eff}_{io}
#
# That is why no per-crosspoint or per-position state is required. The state is ``(B, K, k)`` with
# ``K = C_in \cdot k_h \cdot k_w`` unrolled kernel rows, exactly analogous to the dense
# ``(B, n_in+1, k)``, and it is shared across all output positions because one physical crossbar
# computes every position.
#
# Why the write drive is a mean over positions, not a sum. A convolution reuses one crossbar for
# every output position. The frame period ``dt`` is fixed, so ``L`` positions share it and each
# receives ``dt/L`` of drive time. Injected charge per position is therefore proportional to
# ``(dt/L) x``, and the total over the frame to ``dt \cdot \mathrm{mean}_\ell(x)``. Summing instead
# would model ``L`` independent crossbars each given the full frame, which is not the hardware
# being simulated, and would scale the injected charge by ``L`` -- 225x at conv1 -- saturating the
# trace on the first frame. ``aggregate="sum"`` is available for that alternative reading and is
# not the default.
#
# NO bias row. The dense layer carries bias as crossbar row ``n_in+1`` and can gate it physically;
# ``MemristiveConv2d`` adds its bias digitally after the array, so there is no row to gate and no
# row to relax. ``SpikingCell`` already zeroes and freezes every memristive bias, which is what
# keeps "array output under zero input is exactly zero" true on this path too. The state therefore
# has ``K`` rows and not ``K+1``, and :meth:`n_rows` says so.
#
# Two paths, and the fast one is the one the network actually takes. When the input carries at
# most one distinct non-zero value ``v``, Poole-Frenkel takes only two values, ``PF(0) = 0`` and
# ``PF(k_V v)``, so it can be evaluated once on the conductance grid and reduced to a matrix that
# depends on neither batch nor output position:
#
# .. math::
#     W^\mathrm{eff}_{io} = \frac{I^{+}_{io} - I^{-}_{io}}{k_I}, \qquad
#     \mathrm{out}_{bo\ell} = \sum_i \mathrm{drive}_{bi\ell}\, f_{bi}\, W^\mathrm{eff}_{io}
#
# With ``f = 1 + g q`` the per-row factor. This is exact, not an approximation, and it is only
# possible because ``q`` is row-indexed and so factors out of the differential pair. It drops the
# Poole-Frenkel evaluation count from ``B L K 2C_out`` to ``K 2C_out``, a factor of ``B L`` --
# 14,400 at conv1 scale.
#
# Both convolutional layers of the reported network qualify: conv1 is fed encoded event frames,
# and the encoding maps a binary event cache onto ``{0, 1.25}`` exactly, while conv2 is fed LIF
# Spike output on ``{0, 1}``. The general per-element path is kept for continuous input, where the
# map genuinely depends on each patch value, and the two are asserted equal on one-valued input --
# That equivalence is the only thing standing between the fast path and a silently different
# Convolution.

import torch
import torch.nn.functional as F

from .devices import single_nonzero_value


class ConvVolatileSynapse:
    """Wraps a :class:`MemristiveConv2d` so each unrolled kernel row carries a relaxation.

    Mirrors :class:`~mnn_torch.volatile.VolatileSynapse`'s interface: explicit state,
    ``out, z = syn(x, z, phase=...)``, ``z = syn.hold(z, seconds)``, and nothing stored on the
    object, so batched sequences cannot contaminate one another.
    """

    def __init__(self, base_layer, profile, k=12, dt=1.0, rho=None, polarity=None,
                 span_decades=(-1.5, 1.15), tmax_tau=21.0, aggregate="mean"):
        self.base = base_layer
        self.profile = profile
        self.trace = KohlrauschTrace(profile.tau_kww, profile.beta, k=k, dt=dt,
                                     span_decades=span_decades, tmax_tau=tmax_tau)
        r = profile.rho if rho is None else float(rho)
        if not (0.0 < r < 1.0):
            raise ValueError(f"rho must be in (0,1) to set A from eq:floorrate; got {r}")
        self.rho = r
        self.gain = (1.0 - r) / r
        self.polarity = polarity or profile.polarity
        self.k = int(k)
        if aggregate not in ("mean", "sum"):
            raise ValueError(f"aggregate must be 'mean' or 'sum', got {aggregate!r}")
        self.aggregate = aggregate

    # -- state ------------------------------------------------------------
    def n_rows(self):
        """``C_in * k_h * k_w`` unrolled rows. NO bias row: see the module docstring."""
        # MemristiveConv2d follows the nn.Conv2d name ``weight``; the dense layer uses
        # ``weights``. Mixing them up is silent until a shape check fires.
        w = self.base.weight
        return int(w.shape[1] * w.shape[2] * w.shape[3])

    def init_state(self, batch, device=None, dtype=None):
        return torch.zeros(int(batch), self.n_rows(), self.k,
                           device=device, dtype=dtype or torch.float32)

    def hold(self, z, duration):
        """Advance ``duration`` seconds with NO drive, exactly as the dense synapse does."""
        n = max(int(round(duration / self.trace.dt)), 0)
        d = torch.as_tensor(self.trace.decays, device=z.device, dtype=z.dtype)
        return z * torch.pow(d, n)

    def read_trace(self, z):
        w = torch.as_tensor(self.trace.weights, device=z.device, dtype=z.dtype)
        return (z * w).sum(-1) / self.trace.norm

    # -- helpers ----------------------------------------------------------
    def _patches(self, x):
        """``(B, K, L)`` unfolded input patches -- the voltage each row sees per position."""
        return F.unfold(x, kernel_size=self.base.kernel_size,
                        stride=self.base.stride, padding=self.base.padding)

    def _row_drive(self, patches):
        """``(B, K)`` drive per row, aggregated over output positions."""
        return patches.mean(-1) if self.aggregate == "mean" else patches.sum(-1)

    def out_hw(self, x):
        kh, kw = self.base.kernel_size
        sh, sw = self.base.stride
        ph, pw = self.base.padding
        return ((x.shape[2] + 2 * ph - kh) // sh + 1,
                (x.shape[3] + 2 * pw - kw) // sw + 1)

    # -- forward ----------------------------------------------------------
    def __call__(self, x, z, phase="read", drive=None, compute_out=True, no_write=False):
        """``(out, z)`` with ``out`` shaped ``(B, C_out, H_out, W_out)``.

        ``compute_out=False`` returns ``(None, z)`` and skips the conductance grid and the
        Poole-Frenkel map entirely. That is exact and not an approximation: ``z <- z*dec + u``
        contains no weights, so a write step whose output is discarded contributes nothing to
        any gradient -- the same property that makes a long write phase affordable on the dense
        path.
        """
        patches = self._patches(x)                                  # (B, K, L)
        u = self._row_drive(patches) if drive is None else drive
        if phase == "hold":
            u = torch.zeros_like(u)
        if no_write:
            # Global non-writing read. The sense voltage still comes from the propagated
            # input, so the layer reports what its state does to that input, but nothing is
            # injected: the state only decays. This is the separation the model already
            # assumes between sensing voltage and state-writing drive, and it is what makes a
            # read non-disturbing on the dense path too.
            #
            # Expressed as a flag, not a zero tensor the caller builds. Passing drive=zeros
            # requires knowing the state's row count, and sizing it from the probe instead of
            # from the state is a real bug this project already shipped once.
            u = torch.zeros(z.shape[0], z.shape[1], device=z.device, dtype=z.dtype)
        dec = torch.as_tensor(self.trace.decays, device=z.device, dtype=z.dtype)
        z = z * dec + u.unsqueeze(-1).to(z.dtype)
        if not compute_out:
            return None, z

        q = self.read_trace(z)                                      # (B, K)
        trace_term = q if self.polarity == "decay" else (1.0 - q)
        factor = (1.0 + self.gain * trace_term)                     # (B, K)

        G, k_I, c, d_epsilon = self.base._grid_and_params(x.device)

        # -- fast path: one PF evaluation, then a pre-computed (K, C_out) matrix ----------
        # The guard mirrors MemristiveConv2d's own: for v != 1 the drive becomes a 0/1 mask,
        # which carries no gradient in x, so that branch is only safe when none is needed.
        v, one_valued = single_nonzero_value(x)
        unit_drive = v is None or bool(v == 1)
        if one_valued and (unit_drive or not x.requires_grad):
            K = self.n_rows()
            Cout = self.base.out_channels
            drive_p = patches if unit_drive else (patches != 0).to(patches.dtype)
            k_V_full = torch.full((1, 1, K, 2 * Cout), self.base.k_V,
                                  device=x.device, dtype=x.dtype)
            if not unit_drive:
                k_V_full = k_V_full * v
            if c is None:
                I_on = (k_V_full * G[None, None, :, :]).reshape(K, 2 * Cout)
            else:
                from .devices import compute_PooleFrenkel_current_torch
                I_on = compute_PooleFrenkel_current_torch(
                    k_V_full, c, d_epsilon).reshape(K, 2 * Cout)
            W_eff = (I_on[:, 0::2] - I_on[:, 1::2]) / k_I           # (K, C_out)
            scaled = drive_p * factor.unsqueeze(-1).to(drive_p.dtype)   # (B, K, L)
            y_cols = torch.einsum("bkl,ko->blo", scaled, W_eff.to(scaled.dtype))
            oh, ow = self.out_hw(x)
            out = y_cols.permute(0, 2, 1).reshape(x.shape[0], Cout, oh, ow)
            return out + self.base.bias.view(1, -1, 1, 1), z
        V = self.base.k_V * patches                                 # (B, K, L)
        # (B, L, K, 1) matches MemristiveConv2d._current_tile's own tile layout
        V_tile = V.permute(0, 2, 1).unsqueeze(-1)
        if c is None:
            I_ind = V_tile * G[None, None, :, :]
        else:
            from .devices import compute_PooleFrenkel_current_torch
            I_ind = compute_PooleFrenkel_current_torch(V_tile, c, d_epsilon)
        # Per-row differential contribution, before the Kirchhoff sum, so the row-indexed
        # trace can be applied to it. _current_tile sums over rows first, which would make
        # the per-row factor inapplicable.
        r_row = (I_ind[..., 0::2] - I_ind[..., 1::2]) / k_I          # (B, L, K, C_out)
        r_row = r_row * factor[:, None, :, None].to(r_row.dtype)
        y_cols = r_row.sum(dim=2)                                   # (B, L, C_out)

        oh, ow = self.out_hw(x)
        out = y_cols.permute(0, 2, 1).reshape(x.shape[0], self.base.out_channels, oh, ow)
        return out + self.base.bias.view(1, -1, 1, 1), z


def cost_note(base_layer, x_shape):
    """What the general path costs against the fast path it declines to use.

    Returned rather than printed, so a caller can record it instead of a reader having to
    trust a comment.
    """
    kh, kw = base_layer.kernel_size
    K = base_layer.weight.shape[1] * kh * kw
    ph, pw = base_layer.padding
    sh, sw = base_layer.stride
    oh = (x_shape[2] + 2 * ph - kh) // sh + 1
    ow = (x_shape[3] + 2 * pw - kw) // sw + 1
    L = oh * ow
    return {"K": int(K), "L": int(L), "out_channels": int(base_layer.out_channels),
            "pf_evaluations_general": int(x_shape[0] * L * K * 2 * base_layer.out_channels),
            "pf_evaluations_fast_path": int(K * 2 * base_layer.out_channels),
            "ratio": float(x_shape[0] * L)}
