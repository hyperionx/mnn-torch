"""Network architectures, and the temporal configuration built on them.

Two groups. The first is the spiking architectures themselves -- the dense and convolutional
memristive networks and their temporal variants. The second is the temporal configuration: the
membrane setting, the capability benchmark, and the schema tags their records carry.

Temporal-network configuration, frozen-replay comparisons and capability.

Public producers:

* :func:`build_cfg` -- the memristive configuration for one temporal cell. It
  combines the device model with the membrane setting (``lif_tau_leak``, a leak in
  timesteps), which is why it lives here and not in :mod:`mnn_torch.devices`: it is
  a *temporal* configuration that happens to carry device parameters, not a device
  configuration.
* :func:`run_capability` -- the four-dataset benchmark at the headline membrane
  leak.

No retention-scaling helpers here, deliberately. A ``D_max = s_D * tau_leak`` law
relating usable delay to the membrane leak has never been measured, so nothing in
this module fits or reports one.
"""
from __future__ import annotations


# ============================================================================
# Spiking architectures
# ============================================================================
import contextlib
import math

import torch
import torch.nn as nn
import snntorch as snn
import torch.nn.functional as F
from .devices import MemristiveLinearLayer, MemristiveConv2d, HomeostasisDropout, HomeostaticRegulariser


def hold_conductance(*layers):
    """Hold the conductance/Poole-Frenkel grid of every memristive layer given, for
    the duration of one forward pass.

    The grid and its PF parameters depend only on the weights, so a timestep loop
    re-derives them identically at every step; this reuses them once per forward
    (see :meth:`MemristiveLinearLayer.hold_conductance`, which also documents why
    the cache must not outlive the forward). Layers that have no such cache -- the
    ideal ``nn.Linear``/``nn.Conv2d`` rung -- are skipped, so this is safe to wrap
    around any model.
    """
    stack = contextlib.ExitStack()
    for layer in layers:
        hold = getattr(layer, "hold_conductance", None)
        if hold is not None:
            stack.enter_context(hold())
    return stack


def _reuses_calls(layer):
    """True when repeated calls of ``layer`` on the same input are guaranteed to
    return the same value, so one such call can be hoisted out of a timestep loop.

    False when the layer re-rolls randomness per call (``disturb_mode``
    ``'fixed'``/``'device'``, or stochastic Poole-Frenkel whose device-to-device
    residual is not frozen): those draws are part of the model's semantics and
    hoisting would consume the RNG differently.
    """
    if not isinstance(layer, (MemristiveLinearLayer, MemristiveConv2d)):
        return True                      # Nn.Linear / nn.Conv2d: pure
    if layer.disturb_conductance and layer.disturb_mode in ("fixed", "device"):
        return False
    if layer.nonlinear and layer.pf_stochastic and not layer.pf_frozen_variability:
        return False
    return True


def beta_from_leak_steps(tau_leak, dt):
    r"""Convert a configured leak timescale into the LIF membrane decay ``beta``.

    A leaky integrator with time constant :math:`\tau` decays over one timestep of length
    :math:`dt` by the factor :math:`\beta = \exp(-dt/\tau)`. That is all this does.

    ``tau_leak`` is a setting, not a measurement. It is a membrane timescale in
    timesteps, chosen for the run like any other hyperparameter; every deposited record
    here uses 8.0 steps. It is emphatically not the measured relaxation: that was
    measured in seconds on an indium tin oxide contact, it is stretched rather than
    exponential, and it enters the network through the synaptic state
    (:class:`mnn_torch.volatile.VolatileSynapse`), never through the membrane. It is not
    "a measured device retention", and the neuron's membrane does not become the device's own
    relaxation.

    ``beta`` is clamped to ``[0, 1)`` as snnTorch requires.
    """
    import math
    beta = math.exp(-float(dt) / float(tau_leak))
    return min(max(beta, 0.0), 1.0 - 1e-6)


def delayed_readout(spikes, readout_steps=None):
    r"""Rate-code an output spike train over only the final ``readout_steps`` steps.

    This is the delayed-response readout of the retention study: a stimulus of length
    :math:`T` is followed by :math:`D` stimulus-free steps and the decision is taken
    over the last :math:`R` steps of the whole window,

    .. math:: \hat{y} = \arg\max_c \sum_{t=T+D-R+1}^{T+D} s^{\mathrm{out}}_c[t],

    So the decision depends on evidence the membrane had to hold across the delay. The
    default full-window sum, :math:`\sum_{t=1}^{T+D}`, includes the stimulus period, in
    which case appended blank steps add nothing and the measurement is insensitive to
    retention -- a short-membrane control then scores its own zero-delay accuracy at
    every delay instead of falling to chance.

    Args:
    - spikes (Tensor): Output spike train, shape ``(steps, batch, classes)`` as returned
      by the temporal models.
    - readout_steps (int | None): :math:`R`. ``None`` or ``>= steps`` reproduces the
      full-window sum, so this is a drop-in for ``spikes.sum(0)``.

    Returns:
    - Tensor: Class scores, shape ``(batch, classes)``.
    """
    if readout_steps is None:
        return spikes.sum(0)
    r = int(readout_steps)
    if r < 1:
        raise ValueError(f"readout_steps must be >= 1, got {readout_steps}")
    return spikes[-r:].sum(0)


class ConfiguredLeaky(snn.Leaky):
    """An ordinary LIF neuron whose leak is given as a timescale instead of a decay.

    ``beta = exp(-dt/tau_leak)`` (see :func:`beta_from_leak_steps`). Semantically
    identical to ``snn.Leaky``; it only changes the units the caller writes the leak in,
    which is convenient when the leak is swept in timesteps. The value is a
    hyperparameter of the run and carries no device measurement.
    """

    def __init__(self, tau_leak, dt, spike_grad=None, **kwargs):
        super().__init__(beta=beta_from_leak_steps(tau_leak, dt),
                         spike_grad=spike_grad, **kwargs)
        self.tau_leak = float(tau_leak)
        self.dt = float(dt)


class AdaptiveLeaky(nn.Module):
    r"""Adaptive leaky integrate-and-fire (alif) neuron -- the lsnn working-memory cell
    of Bellec et al. (NeurIPS 2018 / Nat. Commun. 2020).

    A plain LIF neuron has one state, the membrane, and a fixed threshold. The alif
    neuron adds a second, slow per-neuron state: an adaptive threshold. Each spike
    raises the threshold; it then decays with its own long time constant
    :math:`\tau_a \gg \tau_m`:

    .. math::
        v_{t}   &= \beta\, v_{t-1} + I_t - z_{t-1}\,\vartheta_{t-1} \\
        b_{t}   &= \rho\, b_{t-1} + z_{t-1},\quad \rho = e^{-\Delta t/\tau_a} \\
        \vartheta_t &= v_{\mathrm{th}} + \gamma\, b_t \\
        z_t     &= H(v_t - \vartheta_t)

    Information written into the slow adaptation state :math:`b` persists for
    :math:`\sim\tau_a`, which is what gives the lsnn its ``long short-term memory''.
    This is the engineered-variable route to a slow timescale: an extra per-neuron state,
    added to reach a long time constant that a plain LIF membrane
    (:class:`ConfiguredLeaky`) does not have. Uses the fast-sigmoid surrogate gradient by
    default, matching the rest of the package.

    Call convention mirrors ``snn.Leaky`` but carries the extra adaptation state:
    ``spk, mem, b = neuron(input, mem, b)``; ``mem, b = neuron.init_alif(shape)``.
    """

    def __init__(self, beta, tau_a, dt=1.0, gamma=1.6, threshold=1.0, spike_grad=None):
        super().__init__()
        import math
        self.beta = float(beta)
        self.rho = math.exp(-float(dt) / float(tau_a))
        self.tau_a = float(tau_a)
        self.dt = float(dt)
        self.gamma = float(gamma)
        self.threshold = float(threshold)
        if spike_grad is None:
            from snntorch import surrogate
            spike_grad = surrogate.fast_sigmoid(slope=25)
        self.spike_grad = spike_grad

    @staticmethod
    def init_alif(shape):
        """Zero membrane + zero adaptation state of the given ``shape``."""
        return torch.zeros(*shape), torch.zeros(*shape)

    def forward(self, input_, mem, b):
        mem = self.beta * mem + input_                   # Leak + integrate this step
        thr = self.threshold + self.gamma * b            # Adaptive threshold (prev b)
        spk = self.spike_grad(mem - thr)                 # Surrogate-gradient spike
        mem = mem - spk * thr                            # Subtract-reset
        b = self.rho * b + spk                           # Slow adaptation update
        return spk, mem, b


def _build_homeostasis(memristive_config):
    """Construct the homeostasis module selected by config.

    Returns ``None`` when homeostasis is disabled. By default the
    firing-rate-dependent :class:`HomeostaticRegulariser`, declared as ``homeo``
    is used; setting ``homeostasis_mode='legacy'`` selects the binary
    :class:`HomeostasisDropout` retained for backward compatibility.
    """
    if not memristive_config.get("homeostasis_dropout", False):
        return None
    if memristive_config.get("homeostasis_mode", "regulariser") == "legacy":
        return HomeostasisDropout()
    return HomeostaticRegulariser(
        r_th=memristive_config.get("homeostasis_r_th", 0.8),
        n=memristive_config.get("homeostasis_n", 1.0),
    )


class LayerBuilder:
    """Helper class to build layers based on the configuration."""

    @staticmethod
    def build_fc_layer(in_features, out_features, memristive_config):
        """Builds either a regular Linear layer or MemristiveLinearLayer."""
        if memristive_config.get("ideal", False):
            return nn.Linear(in_features, out_features)
        return MemristiveLinearLayer(in_features, out_features, memristive_config)

    @staticmethod
    def build_conv_layer(
        in_channels, out_channels, kernel_size, stride, padding, memristive_config
    ):
        """Builds either a regular Conv2d layer or MemristiveConv2d."""
        if memristive_config.get("ideal", False):
            return nn.Conv2d(
                in_channels, out_channels, kernel_size, stride=stride, padding=padding
            )
        return MemristiveConv2d(
            in_channels, out_channels, kernel_size, stride, padding, memristive_config
        )


class BaseSNN(nn.Module):
    """Base class to handle the basic operations of an SNN."""

    def __init__(self, beta, spike_grad, num_steps, memristive_config):
        super().__init__()
        self.beta = beta
        self.spike_grad = spike_grad
        self.num_steps = num_steps
        self.memristive_config = memristive_config
        self.homeostasis_threshold = memristive_config.get("homeostasis_threshold", 100)

    def initialize_lif(self, num_layers):
        """Initialize the LIF neurons -- ordinary leaky integrators either way.

        The membrane is a configured hyperparameter and is never taken from a device
        measurement. ``beta`` may be given directly, or as a timescale in timesteps via
        ``lif_tau_leak``, in which case :class:`ConfiguredLeaky` converts it. The two are
        the same neuron; only the units of the setting differ. Volatility that comes from
        the measured relaxation lives in the synapse
        (:class:`mnn_torch.volatile.VolatileSynapse`), not here.
        """
        tau_leak = self.memristive_config.get("lif_tau_leak")
        if tau_leak is None:
            return [
                snn.Leaky(beta=self.beta, spike_grad=self.spike_grad)
                for _ in range(num_layers)
            ]
        dt = self.memristive_config.get("lif_dt", 1.0)
        return [
            ConfiguredLeaky(tau_leak=tau_leak, dt=dt, spike_grad=self.spike_grad)
            for _ in range(num_layers)
        ]


class MSNN(BaseSNN):
    def __init__(
        self, num_inputs, num_hidden, num_outputs, num_steps, beta, memristive_config
    ):
        super().__init__(
            beta,
            spike_grad=None,
            num_steps=num_steps,
            memristive_config=memristive_config,
        )

        # Build layers
        self.fc1 = LayerBuilder.build_fc_layer(
            num_inputs, num_hidden, memristive_config
        )
        self.fc2 = LayerBuilder.build_fc_layer(
            num_hidden, num_outputs, memristive_config
        )

        # Initialize LIF neurons
        self.lif1, self.lif2 = self.initialize_lif(2)

        # Initialize homeostasis module if needed (firing-rate-dependent
        # regulariser by default; legacy binary dropout if configured).
        self.drop_layer = _build_homeostasis(memristive_config)

    def forward(self, x):
        mem1, mem2 = self.lif1.init_leaky(), self.lif2.init_leaky()
        spk1_rec, mem1_rec = [], []
        spk2_rec, mem2_rec = [], []

        # The input is constant current-injection: x does not change across timesteps,
        # and the device-fixed fault mask + frozen PF residual are sampled once and cached
        # (see MemristiveLinearLayer). So fc1(x) is loop-invariant -- computing it once
        # instead of num_steps times is numerically identical and removes the dominant
        # redundant cost (the big input-layer Poole-Frenkel per-synapse tensor, evaluated
        # ~num_steps fewer times). fc2 stays in the loop: it depends on spk1, which varies.
        cur1 = self.fc1(x)

        with hold_conductance(self.fc2):
            for _ in range(self.num_steps):
                # First layer (current precomputed above; LIF state still steps per
                # timestep)
                spk1, mem1 = self.lif1(cur1, mem1)

                # Collect spikes
                spk1_rec.append(spk1)
                mem1_rec.append(mem1)

                # Apply drop layer
                if self.drop_layer and len(spk1_rec) >= self.homeostasis_threshold:
                    spk1_window = torch.stack(
                        spk1_rec[-self.homeostasis_threshold :], dim=0
                    )
                    spk1 = self.drop_layer(spk1_window)

                # Second layer
                cur2 = self.fc2(spk1)
                spk2, mem2 = self.lif2(cur2, mem2)

                # Collect spikes
                spk2_rec.append(spk2)
                mem2_rec.append(mem2)

        return torch.stack(spk2_rec, dim=0), torch.stack(mem2_rec, dim=0)


class TemporalMSNN(BaseSNN):
    """Fully-connected spiking network that streams a time-series input across its
    timesteps, so the LIF neurons perform genuine temporal integration of the signal
    as it unfolds -- unlike MSNN, which feeds a static (flattened) input identically
    at every timestep. Built for time-series such as eeg: at network-timestep ``t`` the
    layer sees the ``t``-th sample of the input (the per-channel vector at that time),
    so spike timing and membrane dynamics encode the signal's temporal/spectral
    structure. This is the SNN capability a flattened static encoding discards, and it
    ties to the retention study: the device's slow relaxation integrates the
    streamed signal over time.

    Input ``x`` has shape ``(T, batch, num_inputs)`` where T is the number of input
    time samples; the network runs for ``T`` steps (``num_steps`` is ignored / set to
    T). ``num_inputs`` is the per-timestep feature count (e.g. eeg channels)."""

    def __init__(self, num_inputs, num_hidden, num_outputs, beta, memristive_config):
        super().__init__(
            beta, spike_grad=None, num_steps=0, memristive_config=memristive_config
        )
        self.fc1 = LayerBuilder.build_fc_layer(num_inputs, num_hidden, memristive_config)
        self.fc2 = LayerBuilder.build_fc_layer(num_hidden, num_outputs, memristive_config)
        self.lif1, self.lif2 = self.initialize_lif(2)
        self.drop_layer = _build_homeostasis(memristive_config)

    def forward(self, x):
        # x: (T, batch, num_inputs) -- a streamed time series.
        T = x.shape[0]
        mem1, mem2 = self.lif1.init_leaky(), self.lif2.init_leaky()
        spk1_rec, spk2_rec, mem2_rec = [], [], []
        # The delayed-response protocol continues every trajectory with 100-320
        # Stimulus-free steps, and fc1 of an all-zero input is the same vector every
        # Time (the crossbar's bias line, which is all that drives it). Computing it
        # once and reusing it is bit-identical -- verified with torch.equal -- and
        # removes the whole blank phase from the input layer's cost. Only done when
        # repeated calls are guaranteed to agree; a layer that re-rolls randomness
        # per call keeps its per-step call (see _reuses_calls).
        cur1_blank = None
        hoist_blank = _reuses_calls(self.fc1)

        with hold_conductance(self.fc1, self.fc2):
            for t in range(T):
                # Fc1 runs on this timestep's input slice (not a static vector) -- the
                # LIF state carries history across t, integrating the signal over time.
                xt = x[t]
                if hoist_blank and not bool(xt.any()):
                    if cur1_blank is None:
                        cur1_blank = self.fc1(xt)
                    cur1 = cur1_blank
                else:
                    cur1 = self.fc1(xt)
                spk1, mem1 = self.lif1(cur1, mem1)
                spk1_rec.append(spk1)

                if self.drop_layer and len(spk1_rec) >= self.homeostasis_threshold:
                    spk1_window = torch.stack(
                        spk1_rec[-self.homeostasis_threshold:], dim=0)
                    spk1 = self.drop_layer(spk1_window)

                cur2 = self.fc2(spk1)
                spk2, mem2 = self.lif2(cur2, mem2)
                spk2_rec.append(spk2)
                mem2_rec.append(mem2)

        return torch.stack(spk2_rec, dim=0), torch.stack(mem2_rec, dim=0)


class MCSNN(BaseSNN):
    def __init__(
        self,
        beta,
        spike_grad,
        num_steps,
        batch_size,
        num_kernels,
        num_conv1,
        num_conv2,
        max_pooling,
        num_outputs,
        memristive_config,
        input_shape=(1, 28, 28),  # Default to MNIST input size
        stride=1,
        padding=0,
    ):
        super().__init__(beta, spike_grad, num_steps, memristive_config)

        # Store configurations
        self.batch_size = batch_size
        self.stride = stride
        self.num_conv1 = num_conv1
        self.num_conv2 = num_conv2
        self.max_pooling = max_pooling

        # Build convolutional layers. With ``conv_ideal=True`` the conv layers are
        # Standard (ideal) and only the final dense layer carries the Poole-Frenkel
        # device model -- the Joksas et al. methodology (PF on dense layers only),
        # which is fast and avoids the conv PF cost entirely. Homeostasis still acts on
        # the inter-layer spike rates regardless. Default (False) applies PF to the
        # conv layers too (beyond Joksas).
        conv_config = memristive_config
        if memristive_config.get("conv_ideal", False):
            conv_config = {**memristive_config, "ideal": True}
        self.conv1 = LayerBuilder.build_conv_layer(
            input_shape[0], num_conv1, num_kernels, stride, padding, conv_config
        )
        self.conv2 = LayerBuilder.build_conv_layer(
            num_conv1, num_conv2, num_kernels, stride, padding, conv_config
        )

        # Initialize LIF neurons
        self.lif1, self.lif2, self.lif3 = self.initialize_lif(3)

        # Calculate flattened size after convolutions and pooling
        self.num_hidden = self._calculate_hidden_size(
            input_shape, num_kernels, stride, padding, max_pooling
        )

        # Build fully connected layer
        self.fc1 = LayerBuilder.build_fc_layer(
            self.num_hidden, num_outputs, memristive_config
        )

        # Initialize homeostasis modules for each LIF layer before the output
        # (firing-rate-dependent regulariser by default; legacy binary dropout
        # if configured).
        self.homeostasis_dropout1 = _build_homeostasis(memristive_config)
        self.homeostasis_dropout2 = _build_homeostasis(memristive_config)

    def _calculate_hidden_size(
        self, input_shape, kernel_size, stride, padding, max_pooling
    ):
        channels, height, width = input_shape
        # Convolutional layer size calculation (with max pooling) for two convolutional layers
        height = ((height + 2 * padding - kernel_size) // stride + 1) // max_pooling
        width = ((width + 2 * padding - kernel_size) // stride + 1) // max_pooling
        height = ((height + 2 * padding - kernel_size) // stride + 1) // max_pooling
        width = ((width + 2 * padding - kernel_size) // stride + 1) // max_pooling
        return height * width * self.num_conv2

    def forward(self, x):
        mem1, mem2, mem3 = (
            self.lif1.init_leaky(),
            self.lif2.init_leaky(),
            self.lif3.init_leaky(),
        )
        spk1_rec, mem1_rec = [], []
        spk2_rec, mem2_rec = [], []
        spk3_rec, mem3_rec = [], []

        # The input is constant current-injection: x does not change across the
        # timesteps, so conv1(x) is loop-invariant and is computed once, exactly as
        # MSNN already does for its fc1 (numerically identical; the LIF state still
        # steps per timestep). Skipped for a layer that re-rolls randomness per call.
        cur1 = None
        if _reuses_calls(self.conv1):
            cur1 = F.max_pool2d(self.conv1(x), self.max_pooling)

        with hold_conductance(self.conv1, self.conv2, self.fc1):
            for _ in range(self.num_steps):
                # First convolutional layer + LIF
                cur1_t = cur1 if cur1 is not None else F.max_pool2d(
                    self.conv1(x), self.max_pooling)
                spk1, mem1 = self.lif1(cur1_t, mem1)

                # Record the raw spike before gating: the regulariser measures this
                # neuron's own firing rate, and HomeostaticRegulariser gates
                # spk_window[-1] (layers.py), so the window must include the current
                # Step. Taking the window before this append made the layer emit the
                # previous step's spikes and drop the current one from the forward
                # path entirely. MSNN/TemporalMSNN always appended first; this brings
                # the convolutional models into line with them.
                spk1_rec.append(spk1)
                mem1_rec.append(mem1)

                # Apply homeostasis dropout after first LIF
                if (
                    self.homeostasis_dropout1
                    and len(spk1_rec) >= self.homeostasis_threshold
                ):
                    spk1_window = torch.stack(
                        spk1_rec[-self.homeostasis_threshold :], dim=0
                    )
                    spk1 = self.homeostasis_dropout1(spk1_window)

                # Second convolutional layer + LIF
                cur2 = F.max_pool2d(self.conv2(spk1), self.max_pooling)
                spk2, mem2 = self.lif2(cur2, mem2)

                # Raw spike recorded before gating (see layer-1 note above).
                spk2_rec.append(spk2)
                mem2_rec.append(mem2)

                # Apply homeostasis dropout after second LIF
                if (
                    self.homeostasis_dropout2
                    and len(spk2_rec) >= self.homeostasis_threshold
                ):
                    spk2_window = torch.stack(
                        spk2_rec[-self.homeostasis_threshold :], dim=0
                    )
                    spk2 = self.homeostasis_dropout2(spk2_window)

                # Fully connected layer + LIF. Use the runtime batch dim (not the
                # hardcoded self.batch_size, which breaks on a final partial batch) and
                # reshape rather than view (the PF conv output may be non-contiguous).
                cur3 = self.fc1(spk2.reshape(spk2.shape[0], -1))
                spk3, mem3 = self.lif3(cur3, mem3)
                spk3_rec.append(spk3)
                mem3_rec.append(mem3)

        return torch.stack(spk3_rec), torch.stack(mem3_rec), torch.stack(spk2_rec)


class TemporalMCSNN(MCSNN):
    """Spatiotemporal spiking net: convolution per frame + temporal integration across
    frames. Combines MemristiveConv2d (spatial features per frame, with the binary-spike
    fast path) with a plain configured LIF membrane that carries state across frames.
    Where MCSNN feeds a single
    static frame identically at every timestep, this streams a clip: at frame t the conv
    stack runs on x[t], and the LIF membranes carry state across t, so the network
    integrates motion/temporal structure. This is the architecture for spatiotemporal
    data (moving digits, event-camera streams) where both spatial conv and temporal
    memory are needed. Identical construction to MCSNN (same conv dims, hidden-size calc,
    device grounding); only the forward streams over the clip.

    Input ``x`` has shape ``(T, batch, C, H, W)`` -- a clip of T frames. ``num_steps`` is
    ignored; the network runs for T frames."""

    def forward(self, x):
        # x: (T, batch, C, H, W)
        T = x.shape[0]
        mem1, mem2, mem3 = (
            self.lif1.init_leaky(),
            self.lif2.init_leaky(),
            self.lif3.init_leaky(),
        )
        spk1_rec, spk2_rec, spk3_rec, mem3_rec = [], [], [], []
        # Stimulus-free frames: conv1 of an all-zero frame is the same map every
        # Time, so it is computed once and reused (bit-identical, verified with
        # Torch.equal). See the TemporalMSNN note.
        cur1_blank = None
        hoist_blank = _reuses_calls(self.conv1)

        with hold_conductance(self.conv1, self.conv2, self.fc1):
            for t in range(T):
                # Conv stack runs on this frame; LIF state carries across frames.
                xt = x[t]
                if hoist_blank and not bool(xt.any()):
                    if cur1_blank is None:
                        cur1_blank = F.max_pool2d(self.conv1(xt), self.max_pooling)
                    cur1 = cur1_blank
                else:
                    cur1 = F.max_pool2d(self.conv1(xt), self.max_pooling)
                spk1, mem1 = self.lif1(cur1, mem1)
                # Raw spike recorded before gating, so the regulariser's window
                # includes the current step (see the MCSNN note above). The previous
                # ordering made this layer emit step t-1's spikes and discard step
                # t's, leaving the network blind to the final frames of every clip.
                spk1_rec.append(spk1)
                if (self.homeostasis_dropout1
                        and len(spk1_rec) >= self.homeostasis_threshold):
                    spk1 = self.homeostasis_dropout1(
                        torch.stack(spk1_rec[-self.homeostasis_threshold:], dim=0))

                cur2 = F.max_pool2d(self.conv2(spk1), self.max_pooling)
                spk2, mem2 = self.lif2(cur2, mem2)
                spk2_rec.append(spk2)
                if (self.homeostasis_dropout2
                        and len(spk2_rec) >= self.homeostasis_threshold):
                    spk2 = self.homeostasis_dropout2(
                        torch.stack(spk2_rec[-self.homeostasis_threshold:], dim=0))

                cur3 = self.fc1(spk2.reshape(spk2.shape[0], -1))
                spk3, mem3 = self.lif3(cur3, mem3)
                spk3_rec.append(spk3)
                mem3_rec.append(mem3)

        return torch.stack(spk3_rec), torch.stack(mem3_rec), torch.stack(spk2_rec)


# --------------------------------------------------------------------------
# Temporal model construction and membrane retuning
# --------------------------------------------------------------------------
# ``set_tau`` and ``build_model`` need ``beta_from_leak_steps``, ``TemporalMSNN``
# and ``TemporalMCSNN``, all defined above, so they live here rather than behind a
# cross-module import.

def zero_bias(model):
    """Zero and freeze every bias Parameter, returning the count.

    Eq. (9) has no bias term, and a trainable bias injects constant current
    during the delay: with biases live, the silent-input diagnostic measured
    100% and the accuracy floor pinned at the MNIST class-0 frequency of 9.80%
    forever instead of decaying. Two tensors for TemporalMSNN, three for
    TemporalMCSNN.
    """
    n = 0
    for mod in model.modules():
        b = getattr(mod, "bias", None)
        if isinstance(b, torch.nn.Parameter):
            with torch.no_grad():
                b.zero_()
            b.requires_grad_(False)
            n += 1
    return n


def set_tau(net, tau: float):
    """Retune every LIF membrane to ``tau_leak = tau``, returning the new beta.

    ``snn.Leaky.beta`` is a 0-dim tensor in snntorch 1.0.0 (verified), so it must
    be filled in place rather than assigned.
    """
    b = beta_from_leak_steps(tau, 1.0)
    for name in ("lif1", "lif2", "lif3"):
        lif = getattr(net, name, None)
        if lif is None:
            continue
        if torch.is_tensor(lif.beta):
            with torch.no_grad():
                lif.beta.fill_(b)
        else:
            lif.beta = b
        if hasattr(lif, "tau_leak"):
            lif.tau_leak = float(tau)
    return b


def build_temporal_model(dataset: str, cfg: dict, batch_size: int, kind=None):
    """The temporal network for ``dataset``, dense or convolutional.

    ``kind`` overrides the registry, which is how N-MNIST is routed through the
    dense model: the headline network is dense on flattened N-MNIST frames, so the
    closest spiking counterpart carries the film on a 578->64 layer rather than the
    conv path's 32->10. A dense entry needs ``num_inputs``/``num_hidden``, which the
    conv registry entries do not carry, so they are derived from ``input_shape``.

    The override is an argument, not a mutation of the shared registry: the shipped
    ``DATASETS`` is never modified.
    """
    from snntorch import surrogate

    from .datasets import DATASETS

    ds = DATASETS[dataset]
    kind = ds["kind"] if kind is None else str(kind)
    if kind == "dense":
        if "num_inputs" not in ds:
            import math as _math
            ds = dict(ds,
                      num_inputs=int(_math.prod(tuple(ds["input_shape"]))),
                      num_hidden=int(ds.get("num_hidden", 64)))
        return TemporalMSNN(ds["num_inputs"], ds["num_hidden"], ds["num_outputs"],
                            beta=0.95, memristive_config=cfg)
    return TemporalMCSNN(
        beta=0.95, spike_grad=surrogate.fast_sigmoid(slope=25),
        num_steps=ds["T"], batch_size=batch_size,
        num_kernels=ds["num_kernels"], num_conv1=ds["num_conv1"],
        num_conv2=ds["num_conv2"], max_pooling=ds["max_pooling"],
        num_outputs=ds["num_outputs"], input_shape=tuple(ds["input_shape"]),
        memristive_config=cfg)


# ============================================================================
# Temporal configuration and capability
# ============================================================================

__all__ = ["build_cfg", "tau_key", "run_capability", "CAP_HEADLINE_TAU",
           "CAP_READOUT_STEPS", "SCHEMA_CELL"]

#: Record schema tag written into every temporal cell result.
SCHEMA_CELL = "mnn-temporal-cell-v1"

#: The membrane retention the capability table is reported at. It is one leak:
#: the table is not a sweep, and 1.3 s and 30 s are not reported here.
CAP_HEADLINE_TAU = 8.0

#: Capability readout window, in network timesteps. Distinct from the retention
#: study's twelve-step probe window -- they are different measurements.
CAP_READOUT_STEPS = 5


def build_cfg(rung: str, tau: float, dev_params, *, pf_variability: str,
              fault_prob: float, stuck_polarity: str, sigma_g: float):
    """Memristive config for one temporal cell.

    ``rung``:
      ``pf_healthy`` -- Poole-Frenkel forward map, no stuck faults (the default;
          the "one device in both roles" synapse).
      ``pf_faulty``  -- as above plus a fixed stuck-fault realisation.
      ``ideal``      -- linear layers, for the membrane-isolating reading of the
          capability table.

    ``pf_variability``:
      ``off``    -- ``pf_stochastic=False``: the deterministic PF mean map. The
          delay is then genuinely input-free (measured: blank-phase hidden drive
          exactly 0.0, zero blank-phase output spikes).
      ``frozen`` -- ``pf_stochastic=True, pf_frozen_variability=True``: full
          device-to-device variability, sampled once per network and held fixed.
          measured consequence: the pos/neg device pair representing the zero
          bias weight then has different residuals, so the crossbar's bias line
          injects a constant differential current (|cur1|max = 0.28) and the
          "blank" delay is not silent -- post-gap spikes in 100% of samples at
          every delay. That current is sample-independent, so it cannot carry
          which-class information, but it does hold membranes near threshold and
          so can extend the apparent hold time. Use ``frozen`` for capability
          (no delay involved) and ``off`` for retention.
    """
    if rung == "ideal":
        cfg = {"ideal": True, "conv_ideal": True}
    else:
        # Training.make_config fits nothing; it only assembles keys around the
        # precomputed 8-tuple, so it is safe to call in a worker.
        from . import training as training
        cfg = training.make_config(
            dev_params,
            prob=float(fault_prob if rung == "pf_faulty" else 0.0),
            homeo=False, nonlinear=True,
            disturb_mode="device_fixed", stuck_polarity=stuck_polarity,
            disturb_conductance=(rung == "pf_faulty"),
            pf_frozen_variability=(pf_variability == "frozen"),
        )
        # disturbance_sigma_g is inert while disturb_conductance is False, but it
        # is pinned and recorded explicitly so the archive never leaves a live
        # lognormal D2D width implicit at its 0.5 default.
        cfg["disturbance_sigma_g"] = float(sigma_g)
        cfg["pf_stochastic"] = (pf_variability == "frozen")
        cfg["conv_ideal"] = False        # PF applies to the conv layers too
    # The membrane is an ordinary single-exponential LIF leak, set in timesteps and
    # fixed at 8.0 for every deposited record. It is a configured control variable, not
    # a device measurement: the measured relaxation reaches the network through the
    # synaptic kernel. The membrane is never shaped from the measured relaxation: no
    # deposited result does that, and the relaxation is a synaptic quantity.
    cfg.update({"lif_tau_leak": float(tau), "lif_dt": 1.0,
                "homeostasis_dropout": False})   # Homeostasis off for every temporal run
    return cfg


def tau_key(tau: float) -> str:
    """Archive key for a membrane retention.

    The no-memory control must key as literally ``"no memory"``: the archive and
    every consumer index it by that string rather than by a number.
    """
    return "no memory" if float(tau) < 0.5 else f"{float(tau):g}"


def run_capability(job: dict) -> dict:
    """Train one network and score it on the full-window readout. Picklable.

    Capability only. Four concerns a combined runner would interleave -- capability,
    a retention sweep, tau replacement across a grid, and a silent-input control --
    are kept apart, and only capability is scored here.
    What this deliberately does not do, and why each omission is safe here:

    * The ``R_SENS`` sliding-window readouts, ``hit``/``empt`` accumulators and
      their empty-window tie-break RNG. These score a delayed window; capability
      has no delay, so there is no window to place.
    * ``truncated_windows``. It records ``(D, R)`` pairs whose readout would start
      before the sequence does -- meaningless without a delay grid.
    * The silent-input control. It asks whether output spikes land in a post-gap
      window; with no gap there is no such window. The control belongs to the
      retention and offset studies, where it is reported.
    * The training curriculum's random stimulus-free gap. Capability trains on the
      standard full-window rate loss, which is what ``delayed_readout(spk, None)``
      computes.

    Order is load-bearing. Data and subsets are resolved before the global seeds
    are set, then the config, then the model, then one warm-up forward -- exactly
    as the original did. The warm-up forces the lazily sampled Poole-Frenkel
    residual and stuck-fault mask, so the device realisation depends only on
    ``torch.manual_seed(seed)`` and the fixed construction order, not on how many
    draws the loader happened to make first. Reordering any of this changes the
    weights.
    """
    import os
    import time

    t_cell = time.time()
    # Thread env must be set before torch initialises. Measured: 6 workers at 1
    # Thread each beat 12 workers at 14 threads each by 2.5x.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import numpy as np
    import torch
    import torch.nn as nn

    from . import datasets as _data
    pass
    from .estimators import log, utcnow

    torch.set_num_threads(int(job.get("threads", 1)))

    dataset = job["dataset"]
    ds = _data.DATASETS[dataset]
    device = torch.device(job["device"])
    seed = int(job["seed"])
    tau_train = float(job["tau_train"])
    timings = {}

    # ---- data (hoisted out of the epoch loop, and before the global seeds) ----
    t0 = time.time()
    Xtr, ytr, Xte, yte = _data.load_arrays(dataset, job["data_root"])
    itr = _data.resolve_subset(ytr, job["train_subset"], job["subset_seed"], "train")
    ite = _data.resolve_subset(yte, job["test_subset"], job["subset_seed"], "test")
    Xtr, ytr = Xtr[itr], ytr[itr]
    Xte, yte = Xte[ite], yte[ite]
    n_train, n_test = len(ytr), len(yte)
    ytr_t = torch.as_tensor(np.asarray(ytr), dtype=torch.long)
    yte_t = torch.as_tensor(np.asarray(yte), dtype=torch.long)
    timings["data"] = time.time() - t0

    # ---- build ---------------------------------------------------------------
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = build_cfg(job["rung"], tau_train, job["dev_params"],
                    pf_variability=job["pf_variability"],
                    fault_prob=job["fault_prob"],
                    stuck_polarity=job["stuck_polarity"],
                    sigma_g=job["sigma_g"])
    net = build_temporal_model(dataset, cfg, job["batch"]).to(device)
    n_bias = zero_bias(net) if job["bias"] == "zero" else 0
    timings["build"] = time.time() - t0

    # ---- warm-up forward: force the lazily sampled device realisation --------
    t0 = time.time()
    with torch.no_grad():
        net(_data.encode(dataset, Xtr[:2], device))
    timings["warmup"] = time.time() - t0

    # ---- train: full-window rate loss, no gap -------------------------------
    t0 = time.time()
    opt = torch.optim.Adam(net.parameters(), lr=job["lr"])
    loss_fn = nn.CrossEntropyLoss()
    B = int(job["batch"])
    epoch_loss = []
    for ep in range(int(job["epochs"])):
        net.train()
        perm = torch.randperm(
            n_train, generator=torch.Generator().manual_seed(seed * 10000 + ep)
        ).numpy()
        losses = []
        for j in range(0, n_train - B + 1, B):     # drop_last=True
            sel = perm[j:j + B]
            xs = _data.encode(dataset, Xtr[sel], device)
            yb = ytr_t[sel].to(device)
            spk = net(xs)[0]
            # Eq. (10) via the library helper, so the training loss and the
            # paper's readout definition cannot drift apart. R=None reproduces the
            # full-window sum, which is what capability scores.
            scores = delayed_readout(spk, None)
            loss = loss_fn(scores, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        epoch_loss.append(float(np.mean(losses)) if losses else float("nan"))
        log(f"[w{os.getpid()} cap {dataset} tau{tau_train:g} s{seed}] "
            f"epoch {ep + 1}/{job['epochs']} loss={epoch_loss[-1]:.4f} "
            f"{time.time() - t0:.0f}s")
    timings["train"] = time.time() - t0

    # ---- evaluate: full-window readout at the trained retention -------------
    t0 = time.time()
    net.eval()
    T0 = ds["T"]
    taus_eval = [float(t) for t in job.get("taus_eval", [tau_train])]
    full_hit = {tau_key(t): 0 for t in taus_eval}
    with torch.no_grad():
        for s in range(0, n_test, int(job["eval_batch"])):
            xb = Xte[s:s + int(job["eval_batch"])]
            yb = yte_t[s:s + int(job["eval_batch"])].to(device)
            xs = _data.encode(dataset, xb, device)
            for tau in taus_eval:
                set_tau(net, tau)
                spk = net(xs)[0]
                cs = torch.cat([torch.zeros((1,) + spk.shape[1:], device=device),
                                spk.cumsum(0)])
                full_hit[tau_key(tau)] += int((cs[T0].argmax(1) == yb).sum())
    set_tau(net, tau_train)
    timings["eval"] = time.time() - t0
    timings["total"] = time.time() - t_cell

    tk_train = tau_key(tau_train)
    return {
        "schema": SCHEMA_CELL, "cell_id": job.get("cell_id"), "kind": "capability",
        "dataset": dataset, "seed": seed, "tau_train": tau_train,
        "config_hash": job.get("config_hash"), "config": job.get("scientific_config"),
        "device": job["device"], "worker_pid": os.getpid(),
        "n_train": int(n_train), "n_test": int(n_test),
        "n_bias_zeroed": int(n_bias),
        "started_utc": job.get("started_utc"), "finished_utc": utcnow(),
        "wall_seconds": {k: float(v) for k, v in timings.items()},
        "epoch_loss": epoch_loss,
        "num_hidden": int(getattr(net, "num_hidden", ds.get("num_hidden", 0))),
        "capability_acc": 100.0 * full_hit[tk_train] / n_test,
        "full_readout": {k: 100.0 * v / n_test for k, v in full_hit.items()},
    }
