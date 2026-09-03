#!/usr/bin/env python3
"""Profile-matched spiking driver: the measured ITO relaxation in the class-output synapse.

The question. Can a measured ITO relaxation, used as the volatile-state kernel of the
class-output synapse, provide the persistent state a spiking network needs after its input
has disappeared?

What "profile-matched" means. Each profile gets its own system: its own trained network and
its own reader, calibrated once at D = 0 before training and then frozen. That is what a
hardware-aware deployment would do. Requiring ITO to use a reader configured for an
exponential is a domain-mismatch stress test, not the primary question; recalibrating at
every delay is too permissive. Both of those already exist in the archive.

The comparison is between profile-adapted systems. Because each profile is trained and
calibrated separately, the two systems differ in more than kernel shape. Nothing here
licenses "kernel shape alone caused the difference".

The volatile layer is the class-output synapse in both architectures, which is what makes
this an architecture replication rather than two unrelated experiments:

    MCSNN   conv1 -> lif1 -> conv2 -> lif2 -> [volatile fc1 32->10] -> lif3
    MSNN    fc1 578->64 -> lif1        ->     [volatile fc2 64->10] -> lif2

``netbench.SpikingCell`` hardcodes ``self.layer = self.net.fc1``, and on the dense path it
streams the input straight into the volatile synapse. Neither is right for MSNN here, so
:class:`OutputVolatileCell` overrides the layer selection, the write path and the probe
amplitude. netbench itself is left untouched -- it is the producer of the deposited arrays.

One consequence of the new placement, recorded. netbench's gauge note says "fc2 (dense path)
sits after the noise injection, so its gain scales signal and noise together and is
snr-neutral". With fc2 now the volatile layer read by the probe, that is no longer true of
it: it sits between the signal and the frozen noise reference, so it is gauge-projected here
exactly as fc1 is on the conv path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import netbench as NB  # Noqa: E402
from mnn_torch import estimators as A  # Noqa: E402
from mnn_torch.networks import MemristiveLinearLayer  # Noqa: E402
from mnn_torch.networks import delayed_readout, hold_conductance  # Noqa: E402

#: The two profiles. `exp_meanlife` is the 23.031 s mean-lifetime-matched exponential.
PROFILES = ("kww", "exp_meanlife")

#: The implemented-mean sensitivity kernel, evaluation-only.
#:
#: why it exists. `exp_meanlife` is matched to the analytic KWW mean lifetime,
#: ``(tau/beta) * Gamma(1/beta) = 23.0323 s``. The 12-mode decomposition the simulation actually
#: integrates does not have that mean: at this study's ``tmax_tau = 1.5 * 226 / 16.033 = 21.1439``
#: it comes out at **23.4285 s**, a **+1.72 %** mismatch. That is easy to miss because
#: ``KohlrauschTrace.mean_lifetime`` (``KohlrauschTrace`` in volatile.py) returns the analytic closed form and never
#: exposes the modes' own first moment, so nothing in the pipeline would ever print the discrepancy.
#:
#: So the primary comparator is described as "matched to the analytic KWW mean", and the mismatch is
#: answered by a real arm rather than a caveat: a single exponential at the implemented mean, swapped
#: in at replay only. `profile_for` accepts ``exp:<tau>`` and sets ``floor = ref["rho"]`` for every
#: arm, so the transient gain ``(1-rho)/rho`` is unchanged and the swap stays clean.
#:
#: It is not a training profile. It never appears on the ``training_profile`` axis, never enters the
#: shared-scale calibration, and is registered only after the reader is frozen.
EXP_MODE_MEAN_TAU = 23.4285
EXP_MODE_MEAN = f"exp:{EXP_MODE_MEAN_TAU:g}"

#: Every kernel a frozen system may be replayed under. The first two are the diagonal/off-diagonal
#: pair; the third is the sensitivity and exists in the confirmation cohort (``B``) only.
EVAL_KERNELS = PROFILES + (EXP_MODE_MEAN,)

#: The declared positive delay at which functional memory is claimed, in realised seconds:
#: the 4 s grid point is 9 hold steps at dt = 0.4525 s, i.e. 4.0725 s. The state-cleared and
#: probe-only controls are scored here and nowhere else in production -- they are delay-invariant by
#: construction (a zeroed tensor does not decay), which the tests assert rather than assume, so a
#: full grid of them would deposit thirteen copies of one number.
MEMORY_DELAY_S = 4.0725

#: The reader, in full. netbench's own `CAL_KEYS` carries only the first four, so two readers
#: differing in probe amplitude or noise fraction would hash identically.
READER_KEYS = ("scale", "mu", "A", "C", "R", "probe_amp", "noise",
               "calib_delay", "calib_cfg")

#: Device tensors that are not in `state_dict` and must be paired explicitly. `dev_id` in
#: netbench hashes these for the volatile layer only.
DEVICE_TENSORS = ("_pf_residual", "_device_fault")


def _digest(obj) -> str:
    """Stable short digest of tensors / arrays / plain values."""
    h = hashlib.sha256()

    def feed(v):
        if isinstance(v, torch.Tensor):
            h.update(np.ascontiguousarray(v.detach().cpu().numpy(),
                                          dtype=np.float64).tobytes())
        elif isinstance(v, dict):
            for k in sorted(v):
                h.update(str(k).encode())
                feed(v[k])
        elif isinstance(v, (list, tuple)):
            for x in v:
                feed(x)
        else:
            h.update(repr(v).encode())
    feed(obj)
    return h.hexdigest()[:16]


def volatile_paths(kind: str):
    """``(volatile module name, every memristive module name)`` for an architecture."""
    if kind == "conv":
        return "fc1", ("conv1", "conv2", "fc1")
    return "fc2", ("fc1", "fc2")


def implemented_mean_lifetime(trace) -> float:
    """First moment of the kernel the simulation actually integrates, from its own modes.

    ``KohlrauschTrace.mean_lifetime`` (``KohlrauschTrace`` in volatile.py) returns the analytic
    ``(tau/beta) * Gamma(1/beta)``, which is the mean of the *target* stretched exponential, not of
    the finite mode expansion fitted to it. The two differ by +1.72 % here, and because the analytic
    form is what the property exposes, the difference is invisible unless it is computed like this.
    """
    w = np.asarray(trace.weights, dtype=float)
    t = np.asarray(trace.mode_taus, dtype=float)
    s = w.sum()
    assert s > 0 and np.isfinite(s), f"mode weights do not sum to a usable value: {s}"
    return float((w * t).sum() / s)


def kernel_crossover(trace, tau_exp: float, t_max: float = 300.0, n: int = 2_000_000):
    """``(t, q)`` where the implemented multi-mode kernel first rises above ``exp(-t/tau_exp)``.

    Computed from the archived mode weights, never from the analytic closed form: the analytic and
    implemented curves cross at materially different places (41.856 s vs 40.963 s against the same
    23.0323 s comparator), and a figure that marks one while plotting the other is simply wrong.
    Returns ``(nan, nan)`` if they never cross inside ``t_max``.
    """
    w = np.asarray(trace.weights, dtype=float)
    mt = np.asarray(trace.mode_taus, dtype=float)
    t = np.linspace(t_max / n, t_max, n)
    q = (w[:, None] * np.exp(-t[None, :] / mt[:, None])).sum(0) / w.sum()
    above = q > np.exp(-t / float(tau_exp))
    if not above.any():
        return float("nan"), float("nan")
    i = int(np.argmax(above))
    return float(t[i]), float(q[i])


def state_age_span(n_frames: int, probe_steps: int, dt: float, delay: float = 0.0):
    """``(youngest, oldest)`` age of sample-dependent state present during the probe.

    This is a span, not a single age, and getting that wrong understates nothing but misstates the
    mechanism. ``VolatileSynapse`` integrates ``z <- z * decays + u``, so with frames written at
    steps ``0..n_frames-1`` and the probe occupying the next ``probe_steps``, the youngest
    contribution is the last frame read at the first probe step (one decay interval) and the oldest
    is the first frame read at the last probe step (``n_frames - 1 + probe_steps`` intervals).
    Note ``n_frames`` frames give ``n_frames - 1`` inter-frame intervals, not ``n_frames``.

    Summing the write and probe windows instead -- ``(n_frames + probe_steps) * dt`` -- treats the
    state as having one age and overstates the oldest contribution.
    """
    assert n_frames >= 1 and probe_steps >= 1, "need at least one frame and one probe step"
    youngest = float(delay) + 1 * float(dt)
    oldest = float(delay) + (int(n_frames) - 1 + int(probe_steps)) * float(dt)
    return youngest, oldest


class OutputVolatileCell(NB.SpikingCell):
    """A ``SpikingCell`` whose volatile synapse is the class-output layer on both paths.

    Three overrides, and nothing else:

    * the volatile layer is ``fc2`` on the dense path, not ``fc1``;
    * ``state_after_write`` runs ``fc1 -> lif1`` on the dense path and writes the volatile
      ``fc2`` state with those hidden spikes, rather than streaming the raw input into it;
    * the probe amplitude is 1, not ``args.v_probe`` -- its 1.25 default belongs to netbench's
      input-side dense placement, not to this one.
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.kind != "dense":
            self.probe_amp = 1.0
            return
        # --- re-point the volatile synapse at fc2, the class-output layer --------------
        self.layer = self.net.fc2
        assert isinstance(self.layer, MemristiveLinearLayer), \
            f"fc2 must be the memristive output synapse, got {type(self.layer).__name__}"
        self.n_syn_in = int(self.layer.weights.shape[1])
        self.n_syn_out = int(self.layer.weights.shape[0])
        assert self.n_syn_out == self.ncls, \
            f"the volatile layer must BE the output layer; got {self.n_syn_out} != {self.ncls}"
        self.out_lif = self.net.lif2
        self.hold_layers = [self.net.fc1, self.net.fc2]
        # The trace was wrapped around fc1 by the base class; re-wrap it on fc2
        self.vs = self._rebuild_vs(self.vs.profile)
        self.gain_nominal = self.vs.gain
        # A and C are per-output-neuron, so they resize with the new layer
        self.A = torch.ones(self.n_syn_out)
        self.C = torch.zeros(self.n_syn_out)
        self.probe_amp = 1.0
        assert any(p is self.layer.weights for p in self.params), \
            "the volatile layer's weights must be trainable parameters"

    def _rebuild_vs(self, prof):
        """Re-wrap the trace around ``self.layer`` using this run's settings."""
        from mnn_torch.volatile import VolatileSynapse
        return VolatileSynapse(self.layer, prof, k=self.args.k, dt=self.dt,
                               span_decades=tuple(self.args.span),
                               tmax_tau=NB.tmax_tau_for(self.args.delays, prof.tau_kww))

    # -- probe -------------------------------------------------------------
    def probe(self, B, n_in=None):
        """A uniform amplitude-1 probe. The 1.25 default belongs to the input-side placement."""
        p = torch.full((B, n_in or self.n_syn_in), float(self.probe_amp))
        assert p.unique().numel() == 1, "probe must be uniform"
        return p

    # -- write -------------------------------------------------------------
    def state_after_write(self, xs):
        """Stream the sample; the spikes that reach the output synapse write its state.

        On the dense path that means ``fc1 -> lif1`` first, and the hidden spikes are what
        drive the volatile ``fc2``. netbench's version streams the raw input straight into
        the volatile layer, which was correct when ``fc1`` was volatile and is wrong now.
        """
        if self.kind != "dense":
            return super().state_after_write(xs)
        net, B = self.net, xs.shape[1]
        z = self.vs.init_state(B)
        with hold_conductance(net.fc1, net.fc2):
            mem1 = net.lif1.init_leaky()          # Hidden membrane, reset per batch
            rate = 0.0
            for t in range(xs.shape[0]):
                spk1, mem1 = net.lif1(net.fc1(xs[t]), mem1)
                rate += float(spk1.detach().mean().item())
                self._last_write_u = spk1.detach()
                _, z = self.vs(spk1, z, phase="write",
                               gate_bias_row=self.args.gate, compute_out=False)
        # Trap 5: a hidden layer at rate ~0 makes everything chance by construction.
        self.diag["hidden_rate"] = rate / xs.shape[0]
        return z

    # -- read --------------------------------------------------------------
    def spike_head(self, outs, gen=None, A=None, C=None, want_driven=False):
        """The volatile current drives the output neurons directly on both paths.

        Netbench routes the dense path through ``lif1 -> fc2 -> lif2`` because ``fc1`` was
        volatile there. Here ``fc2`` IS the read layer, so applying it again downstream
        would double-count it; the read goes straight into ``lif2``.
        """
        if self.kind != "dense":
            return super().spike_head(outs, gen=gen, A=A, C=C, want_driven=want_driven)
        net = self.net
        A = self.A if A is None else A
        C = self.C if C is None else C
        mem = net.lif2.init_leaky()               # Output membrane, reset per call
        rec, driven = [], []
        for r, out in enumerate(outs):
            cur = out if self.scale is None else (out - self.mu[r]) / self.scale
            if gen is not None and self.args.noise > 0:
                cur = cur + self.args.noise * torch.randn(cur.shape, generator=gen)
            cur = A * cur + C
            s, mem = net.lif2(cur, mem)           # Not net.fc2(...) -- fc2 is the read layer
            driven.append(s)
            rec.append(s)
        if want_driven:
            return delayed_readout(torch.stack(driven), self.R)
        return delayed_readout(torch.stack(rec), self.R)


# ===========================================================================
# Device pairing
# ===========================================================================
def materialise(cell, xs, bs=8):
    """Force the lazy device tensors into existence with a write and a read.

    ``_pf_residual`` and ``_device_fault`` are ``None`` until first use (`layers.py:166`,
    `:116`). A write-only pass is not enough: ``state_after_write`` calls the volatile synapse
    with ``compute_out=False``, which deliberately skips the PF map, so the volatile layer's
    residual is still ``None`` afterwards. Measured: pairing on a write-only pass left
    ``fc2._pf_residual`` unset, it was then drawn independently per profile at the first read,
    and the two systems silently diverged in the device realisation the pairing exists to fix.
    So the read is part of materialisation, not an afterthought.

    Legitimately absent is not the same as not materialised, and conflating them made a
    documented configuration unrunnable. ``layers.py:336`` treats the residual as fine to be
    ``None`` when the layer is linear or ``pf_stochastic`` is off, and ``temporal.build_cfg``'s own
    docstring prescribes ``off`` for retention work -- so an unconditional non-None assertion
    killed ``--pf-variability off`` on the first call, blaming the PF map for a setting the
    operator chose deliberately. The guard now asks the layer what it should have.
    """
    with torch.no_grad():
        z = cell.state_after_write(xs[:, :bs])
        cell.reads(z)
    vol, _ = volatile_paths(cell.kind)
    m = getattr(cell.net, vol)
    expects_pf = bool(getattr(m, "nonlinear", False) and getattr(m, "pf_stochastic", False))
    if expects_pf:
        assert getattr(m, "_pf_residual", None) is not None, (
            f"{vol} is configured for a stochastic Poole-Frenkel map (nonlinear and "
            f"pf_stochastic), but _pf_residual is still unset after a write+read, so nothing "
            f"can be paired")
    return cell


def device_digest(cell) -> dict:
    """``{module path: digest}`` over every memristive layer, not only the volatile one."""
    _, paths = volatile_paths(cell.kind)
    out = {}
    for name in paths:
        mod = getattr(cell.net, name)
        out[name] = _digest({t: getattr(mod, t, None) for t in DEVICE_TENSORS})
    return out


def pair_devices(canonical, other, xs) -> dict:
    """Copy the canonical system's device realisation into ``other``, path by path.

    Order matters: materialise the canonical system first, copy, assert, and only then
    calibrate and train. A single ``dev_id`` would only prove equality for the volatile
    layer.
    """
    materialise(canonical, xs)
    materialise(other, xs)
    _, paths = volatile_paths(canonical.kind)
    for name in paths:
        src, dst = getattr(canonical.net, name), getattr(other.net, name)
        for t in DEVICE_TENSORS:
            v = getattr(src, t, None)
            if v is None:
                # Legitimately absent (e.g. no faults configured) -- must match on both
                assert getattr(dst, t, None) is None, \
                    f"{name}.{t}: canonical is unset but the pair is set"
                continue
            setattr(dst, t, v.detach().clone() if isinstance(v, torch.Tensor) else v)
    a, b = device_digest(canonical), device_digest(other)
    assert a == b, f"device pairing failed: {a} != {b}"
    return a


# ===========================================================================
# Two-stage calibration
# ===========================================================================
def measure_spread(cell, xs, idx, bs=256) -> float:
    """Raw D = 0 spread of the probe read, without noise, on given training indices.

    The reduction axis is the whole quantity, and it is netbench's, not a fresh choice.
    ``torch.stack(outs)`` is ``(R, batch, n_out)``; ``SpikingCell.calibrate`` takes
    ``O0.std(1).mean()`` (`netbench.py:993`) -- the sample-to-sample spread, averaged over probe
    steps and neurons. That is the signal: how much the read moves when the input changes.

    Measured cost of getting it wrong. This function first reduced over ``dim=-1``, the class
    axis, which measures how much the read varies between output neurons within one sample --
    a quantity dominated by the frozen per-synapse Poole-Frenkel pedestal, which is fixed per
    network and carries no signal at all. On MSNN/N-MNIST it returned 945.8 against the correct
    142.0, i.e. 6.66x too large, with the pedestal itself 5.4x the true spread. Since injected
    noise is ``noise_frac * scale``, every accuracy in the campaign would have been scored at
    6.7x the pre-registered noise floor, and three independent reproductions flipped the sign of
    the primary paired difference on the axis alone.
    """
    with torch.no_grad():
        z = cell.state_after_write(xs[:, idx[:bs]])
        outs, _ = cell.reads(z)
        return float(torch.stack(outs).std(1).mean().item())


def calibration_ok(v) -> bool:
    """A spread is usable iff it is finite and strictly positive."""
    return bool(np.isfinite(v)) and v > 0.0


def set_operating_point(cell, xs, idx, shared_scale, bs=256):
    """Stage two: fit ``mu``, ``A``, ``C`` against the shared scale, once.

    ``calibrate`` is never called: it asserts ``scale is None`` and would re-derive its own
    denominator, which is the coupling this two-stage split exists to break. But the split is
    meant to change only the denominator -- everything downstream of it is netbench's, reused
    rather than reimplemented:

    * ``mu`` is ``stack(outs).mean(1)``, shape ``(R, n_out)``, per neuron (`netbench.py:1026`,
      including its own shape assertion). A per-step scalar cannot cancel a per-neuron pedestal
      ramp across the probe window; measured, the scalar form inflated the reported paired
      difference by about 4x.
    * ``A`` and ``C`` come from ``_fit_operating_point`` (`netbench.py:1028`), the bounded
      feedback controller that lands the spike counts at the designed ``R/2`` mean and ``R/4``
      spread. Hardcoding ``A = 1`` left the readout at 0.62 spikes of 12 -- the near-silent,
      tie-heavy regime the controller exists to escape -- and the sign of the primary difference
      turned on whether the gain the design says to fit was actually fitted.

    Reimplementing either of those is how the two-stage split silently became a different
    experiment, so this function now derives them from the same code the archive used.
    """
    cell.scale = float(shared_scale)
    with torch.no_grad():
        z = cell.state_after_write(xs[:, idx[:bs]])
        outs, _ = cell.reads(z)
        cell.mu = torch.stack(outs).mean(1).detach().clone()      # (R, n_out), per neuron
        assert cell.mu.dim() == 2 and cell.mu.shape[0] == cell.R, \
            f"mu must be (R, n_out), got {tuple(cell.mu.shape)}"
        cell.calib_delay = 0.0
        cell.scale_src = "shared-max-spread"
        cell.w0 = float(cell.layer.weights.abs().max().item())
    op_mean, op_sd = cell._fit_operating_point(outs)              # Fits a and C
    cell.op_count_mean, cell.op_count_sd = op_mean, op_sd
    bad = [k for k in ("mu", "A", "C")
           if not bool(torch.isfinite(getattr(cell, k)).all())]
    assert not bad, f"non-finite reader parameters after calibration: {bad}"
    return cell


def reader_snapshot(cell) -> dict:
    """The complete operational reader, so two readers cannot hash alike while differing."""
    return {"scale": cell.scale, "mu": cell.mu.detach().clone(),
            "A": cell.A.detach().clone(), "C": cell.C.detach().clone(),
            "R": int(cell.R), "probe_amp": float(cell.probe_amp),
            "noise": float(cell.args.noise), "calib_delay": float(cell.calib_delay),
            "calib_cfg": cell.cfg_id}


def reader_restore(cell, snap):
    for k in ("scale", "mu", "A", "C", "calib_delay"):
        v = snap[k]
        setattr(cell, k, v.detach().clone() if isinstance(v, torch.Tensor) else v)
    cell.probe_amp = snap["probe_amp"]
    return cell


# ===========================================================================
# Delays
# ===========================================================================
def realised_delays(delays, dt):
    """``[(requested, steps, realised)]``. ``hold`` rounds, and at dt = 0.4525 s the
    D = 2 s point is realised as 1.81 s -- a 9.5 % error that D_max must not inherit."""
    out = []
    for D in delays:
        n = max(int(round(float(D) / dt)), 0)
        out.append((float(D), n, n * dt))
    return out


# ===========================================================================
# Replay
# ===========================================================================
#: Noise keying base. The key deliberately excludes the profile and the delay, so paired
#: systems draw identical evaluation noise and a profile difference can never be a
#: difference in draws. Including the batch index makes it independent of loop order too.
NOISE_BASE = 777_000


#: Field widths for the evaluation-noise key. The batch field must exceed the batch count, or
#: the fields alias: at the original 100 it took only ``--n-test 10000`` (157 batches at 64) for
#: batch 100 of repetition 0 and batch 0 of repetition 1 to draw the same tensor, so 570 keys
#: collided and the "average over independent repetitions" step would have averaged replicates
#: sharing a third of their draws. Latent at the specified 2,000 samples; one flag away from
#: firing, which is exactly the kind of thing that should not be left to a flag.
NOISE_BI, NOISE_REP = 100_000, 1_000_000


def noise_gen(seed: int, rep: int, bi: int):
    assert 0 <= int(bi) < NOISE_BI, (
        f"batch index {bi} exceeds the noise-key field width {NOISE_BI}; widen NOISE_BI rather "
        f"than let repetitions alias onto each other")
    return torch.Generator().manual_seed(NOISE_BASE + int(seed) * NOISE_REP * 16
                                         + int(rep) * NOISE_REP + int(bi))


def write_cache(cell, xs, bs):
    """One post-write state per batch, in batch order.

    Reused across every delay, every noise repetition and the gain-zero ablation. Sound
    because ``gain`` scales the read (``VolatileSynapse.read`` in volatile.py), so the written state does not
    depend on it -- asserted by :func:`prove_gain_only_affects_read`.
    """
    out = []
    with torch.no_grad():
        for i in range(0, xs.shape[1], bs):
            out.append(cell.state_after_write(xs[:, i:i + bs]))
    return out


def _held(cell, zc, steps, clear_state=False):
    """The per-batch state the probe actually sees, after the hold and any clearing.

    ``clear_state`` implements the state-cleared control: the write and the hold happen exactly as
    normal, and the held volatile tensor is then zeroed immediately before the probe. **Only the held
    tensor is zeroed** -- weights, device tensors, scale, reader and probe inputs are untouched, which
    is what makes this a control on the stored state rather than on the system.

    Zeroing after the hold is deliberately the same object as zeroing before it, so delay-invariance
    of the cleared condition is structural rather than something to hope for; the test asserts it.
    """
    with torch.no_grad():
        # Exactly VolatileSynapse.hold's body, device and dtype included, but taking the
        # step count directly so the requested seconds are not rounded a second time.
        def _hold(z):
            if steps <= 0:
                return z
            d = torch.as_tensor(cell.vs.trace.decays, device=z.device, dtype=z.dtype)
            return z * torch.pow(d, steps)
        zs = [_hold(z) for z in zc]
        if clear_state:
            zs = [torch.zeros_like(z) for z in zs]
    return zs


def probe_only_cache(cell, xs, bs):
    """A write cache in which the write never happened: zero initial state, right shapes.

    This is deliberately a different code path from ``clear_state``, which writes normally and then
    zeroes the held tensor. Implementing probe-only as "clear_state by another name" would make the
    required state-cleared/probe-only identity true by construction and therefore untestable -- the
    same mistake as a randomness test that restates the key formula instead of calling it. Here the
    stimulus is genuinely never presented, so the identity is a real check on whether the write
    leaves anything behind outside the volatile tensor.
    """
    out = []
    with torch.no_grad():
        for i in range(0, xs.shape[1], bs):
            out.append(cell.vs.init_state(xs[:, i:i + bs].shape[1]))
    return out


def prespike_currents(cell, zc, steps, clear_state=False, gain=None):
    """Digest and summary of the pre-spike read currents, before the threshold.

    Why accuracy cannot do this job. The state-cleared and gain-zero conditions both land at exactly
    ``1/n_classes`` -- a degenerate all-tie output -- so no accuracy comparison can show that they are
    different interventions. They differ upstream of the threshold: at ``gain = 0`` the trace term is
    suppressed for all R probe steps, whereas a cleared state is *re-charged by the probe itself*,
    which drives the synapse for R*dt seconds. That difference lives in the currents, so the
    non-equivalence test reads the currents.
    """
    nominal = cell.vs.gain
    try:
        if gain is not None:
            cell.vs.gain = float(gain)
        zs = _held(cell, zc, steps, clear_state=clear_state)
        with torch.no_grad():
            outs = [torch.stack(cell.reads(z)[0]) for z in zs]
        flat = torch.cat([o.reshape(-1) for o in outs])
        return {"digest": _digest(flat),
                "abs_mean": float(flat.abs().mean().item()),
                "abs_max": float(flat.abs().max().item()),
                "std": float(flat.std().item())}
    finally:
        cell.vs.gain = nominal


def evaluate_cached(cell, zc, y, steps, bs, noise_reps, clear_state=False):
    """``(mean_acc, per_rep_accs, ties)`` at a delay of ``steps`` hold steps, no gradients.

    ``steps`` is the realised delay in hold steps, not the requested seconds: ``hold``
    rounds, and at dt = 0.4525 s the 2 s point is 4 steps = 1.81 s.

    ``clear_state`` runs the state-cleared control through this identical read path, so the control
    and the reported condition cannot diverge in anything except the state itself.
    """
    accs, ties = [], 0
    with torch.no_grad():
        zs = _held(cell, zc, steps, clear_state=clear_state)
        for r in range(noise_reps):
            hit, n = 0.0, 0
            for bi, z in enumerate(zs):
                outs, _ = cell.reads(z)
                lo = cell.spike_head(outs, gen=noise_gen(cell.seed, r, bi))
                a, nf, nt, h = NB.score(lo, y[bi * bs: bi * bs + lo.shape[0]], cell.ncls)
                if not np.isfinite(a):
                    return float("nan"), [], -1
                hit += a * lo.shape[0]
                n += lo.shape[0]
                ties += nt
            accs.append(hit / n)
    return float(np.mean(accs)), accs, ties


def prove_gain_only_affects_read(cell, xs, bs=8):
    """The written state is gain-independent; only the read changes. Proven, not asserted.

    This is what licenses one write cache serving both the transient-enabled and the
    transient-gain-zero condition.
    """
    nominal = cell.gain_nominal
    with torch.no_grad():
        cell.vs.gain = nominal
        z_on = cell.state_after_write(xs[:, :bs]).clone()
        r_on = torch.stack(cell.reads(z_on)[0]).clone()
        cell.vs.gain = 0.0
        z_off = cell.state_after_write(xs[:, :bs]).clone()
        r_off = torch.stack(cell.reads(z_off)[0]).clone()
        cell.vs.gain = nominal
    same_state = bool(torch.equal(z_on, z_off))
    read_changed = float((r_on - r_off).abs().max().item())
    return {"written_state_identical": same_state,
            "max_read_difference": read_changed}


def probe_only_control(cell, y, bs, noise_reps, floor, cp):
    """Zero written state, probe only: must sit at chance, scored against the real labels.

    What it establishes. The twelve amplitude-1 probe steps are a driven sensing window, not a
    passive read -- they drive and decay the transient for 5.43 s. With no written state, the
    read is the frozen per-synapse Poole-Frenkel pedestal plus that drive, which is fixed per
    network and identical for every sample. If it were nonetheless decodable, part of every
    reported accuracy would be the probe's own signature rather than the stored state.

    It returns an accuracy, scored against ``y`` through the same ``NB.score`` as every other
    cell, which is what makes it a control: a sample-independent read yields one constant
    prediction, so the accuracy must land at the majority-class frequency, at or below the
    Clopper-Pearson bound.
    """
    accs, n_ties = [], 0
    with torch.no_grad():
        for r in range(noise_reps):
            hit, n = 0.0, 0
            for i in range(0, len(y), bs):
                b = min(bs, len(y) - i)
                outs, _ = cell.reads(cell.vs.init_state(b))
                lo = cell.spike_head(outs, gen=noise_gen(cell.seed, r, i // bs))
                acc, _nf, nt, _h = NB.score(lo, y[i:i + b], cell.ncls)
                hit += acc * b
                n += b
                n_ties += nt
            accs.append(hit / n)
    mean = float(np.mean(accs))
    return {"acc": mean, "reps": accs, "ties": n_ties, "floor": float(floor),
            "cp95": float(cp), "at_chance": bool(mean <= cp)}


def active_kernel_is(cell, profile: str) -> bool:
    """Is the trace currently installed the one named by ``profile``?

    Checked before every evaluation, so a cell cannot be scored under a kernel other than the
    one it names: a row whose diagonal was evaluated on the off-diagonal kernel would report a
    delta of exactly zero and look like a null result.
    """
    want = NB.profile_for(profile)
    got = cell.vs.profile
    return (abs(got.tau_kww - want.tau_kww) < 1e-9
            and abs(got.beta - want.beta) < 1e-9)


def swap_kernel(cell, profile: str, expect_net: str, expect_reader: str,
                expect_dev: dict) -> None:
    """Substitute the evaluation kernel in a fixed system, and prove it is still that system.

    Only the trace changes. The swap is clean because ``profile_for`` sets ``floor = ref["rho"]``
    for every arm, so ``VolatileSynapse.gain = (1-r)/r`` is identical across profiles: only
    ``tau`` and ``beta`` move, hence the mode decays and weights. That is asserted, not assumed.

    A swap that moved the network, the reader or any device realisation would be a different
    system rather than the same system under a different kernel, so all three are re-checked.
    """
    gain_before = cell.vs.gain
    cell.vs = cell._rebuild_vs(NB.profile_for(profile))
    assert abs(cell.vs.gain - gain_before) < 1e-12, (
        f"the kernel swap moved the transient gain ({gain_before} -> {cell.vs.gain}); rho is "
        f"supposed to be profile-invariant, so this is a confound, not a substitution")
    cell.gain_nominal = cell.vs.gain
    assert net_digest(cell) == expect_net, "the kernel swap moved the network"
    assert _digest(reader_snapshot(cell)) == expect_reader, "the kernel swap moved the reader"
    assert device_digest(cell) == expect_dev, "the kernel swap moved a device realisation"


# ===========================================================================
# One seed: pair -> calibrate -> train -> freeze -> replay
# ===========================================================================
def net_digest(cell) -> str:
    return _digest({k: v for k, v in cell.net.state_dict().items()})


def bias_row_gated(cell) -> dict:
    """The volatile output layer's bias row must be gated and zero.

    This replaces C24, which is not applicable here. C24 fed ``fc2`` a zero input to isolate
    its bias row while it sat downstream of the volatile layer; the volatile layer is now the
    output layer, so nothing is downstream and there is no zero-input configuration to test.
    Reusing C24's "integrate the offset over the probe window and compare to threshold"
    arithmetic on an actively probed layer measures the static probe current, not the bias
    row -- it reported 9.19 vs a threshold of 1.0 and would have failed on every seed.

    The direct check is that the bias row is gated and exactly zero. netbench already zeroes
    every ``MemristiveLinearLayer`` bias in ``SpikingCell.__init__`` (`:809-813`) because the
    row is a real crossbar row that also enters ``max|weights_and_bias|``, where a trainable
    bias could silently become the layer's global gain. The functional controls are separate
    and stronger: the gain-zero condition must give D_max = 0, and the probe-only control must
    sit at chance.
    """
    from mnn_torch.networks import MemristiveLinearLayer as _MLL
    biases = {n: float(m.bias.abs().max().item())
              for n, m in cell.net.named_modules() if isinstance(m, _MLL)}
    with torch.no_grad():
        outs, _ = cell.reads(cell.vs.init_state(4))
        cur = torch.stack([(o - cell.mu[r]) / cell.scale for r, o in enumerate(outs)])
        static = float((cell.A * cur + cell.C).abs().max().item())
    return {"gate_flag": bool(cell.args.gate),
            "bias_abs_max_per_layer": biases,
            "all_bias_rows_zero": all(v == 0.0 for v in biases.values()),
            "probe_amp": float(cell.probe_amp),
            "zero_state_static_current_max": static}


def run_seed(a, data, seed, *, timing_only=0, bs_cache=64, cohort="A", train_profiles=None):
    """One seed, fully paired. Returns a record dict.

    ``train_profiles`` selects which profiles are trained. The confirmation cohort passes
    ``("kww",)``:

        Both profiles are instantiated to preserve shared-scale calibration; only the ITO cell is
        trained, and that cell is replayed under all three evaluation kernels.

    Instantiating both is not optional -- the shared scale is ``max(s_kww, s_exp)`` and needs both
    noiseless D=0 spreads. Skipping the exponential *training* is safe because each cell draws from
    its own ``self.gen``, so the ITO cell's trained digest and replay accuracies do not depend on
    whether or when the other arm trains; the test asserts that rather than trusting it.
    """
    xtr, ytr, xte, yte, T, n_in, ncls, nat = data
    xtr2, ytr2, xva, yva = NB.split_val(xtr, ytr, a.val_frac, a.seed0)
    floor, _ = NB.empirical_floor(yte, ncls)
    cp = NB.cp_upper(int(round(floor * len(yte))), len(yte))
    t0 = time.time()

    cells = {pf: OutputVolatileCell(pf, n_in, ncls, a, seed, delays=a.delays, nat=nat)
             for pf in PROFILES}
    # 1. device pairing, before any calibration or training
    dev = pair_devices(cells[PROFILES[0]], cells[PROFILES[1]], xtr2)
    init_net = {pf: net_digest(c) for pf, c in cells.items()}
    assert init_net[PROFILES[0]] == init_net[PROFILES[1]], \
        "paired systems must start from identical weights"

    # 2. calibration, stage one: raw noiseless D=0 spread on training indices only
    n_cal = min(256, xtr2.shape[1])
    cal_idx = np.arange(n_cal)
    spread = {pf: measure_spread(c, xtr2, cal_idx) for pf, c in cells.items()}
    bad = [pf for pf, v in spread.items() if not calibration_ok(v)]
    if bad:
        return {"seed": seed, "status": "calibration_failed", "profiles_failed": bad,
                "spread": spread, "device_digest": dev}
    shared = float(max(spread.values()))
    # 3. calibration, stage two: operating point against the shared scale
    for c in cells.values():
        set_operating_point(c, xtr2, cal_idx, shared)
    reader = {pf: reader_snapshot(c) for pf, c in cells.items()}
    rhash = {pf: _digest(reader[pf]) for pf in cells}

    # 3b. structural controls, recorded rather than merely documented. Each of these was a
    #     function the driver described as its licence and then never called, so the deposited
    #     record carried no evidence for a control the prose asserted.
    gating = {pf: bias_row_gated(c) for pf, c in cells.items()}
    for pf, g in gating.items():
        assert g["gate_flag"], (
            f"{pf}: --gate is off, so the volatile output layer's bias row is driven at the "
            f"probe amplitude on every read step. Its standing offset imitates retention on the "
            f"very layer whose retention is being measured; this run would be uninterpretable")
        assert g["all_bias_rows_zero"], \
            f"{pf}: a memristive bias row is non-zero: {g['bias_abs_max_per_layer']}"
    # The gain proof and the probe-only control belong to the frozen system (step 5b): both
    # read through the trained weights, so running them here would describe a system that never
    # produced a reported number.

    # 4. train at D = 0. The confirmation cohort trains the ITO arm only; the exponential arm is built and
    #    calibrated above, which is all the shared scale needs from it.
    tp = tuple(PROFILES if train_profiles is None else train_profiles)
    assert set(tp) <= set(PROFILES), f"train_profiles must be a subset of {PROFILES}, got {tp}"
    epochs = timing_only or a.epochs
    train = {}
    for pf in tp:
        c = cells[pf]
        t1 = time.time()
        traj, nan_step, info = c.train(xtr2, ytr2, 0.0, epochs, a.bs, a.lr,
                                       xval=xva, yval=yva, patience=a.patience)
        train[pf] = {"converged": bool(info["converged"]), "best_epoch": info["best_epoch"],
                     "epochs_run": info.get("epochs_run"), "hit_cap":
                         bool(info.get("epochs_run") == epochs),
                     "left_plateau": info.get("left_plateau"), "nan_step": nan_step,
                     "seconds": time.time() - t1,
                     "hidden_rate": c.diag.get("hidden_rate")}
        print(f"    [train] {pf:<13} conv={info['converged']} "
              f"best_epoch={info['best_epoch']} {train[pf]['seconds']:.1f}s", flush=True)

    # 5. freeze and assert the reader survived training untouched. Only trained cells are frozen,
    #    replayed or reported; an untrained arm exists solely to have contributed its D=0 spread.
    trained = {pf: cells[pf] for pf in tp}
    final_net = {pf: net_digest(c) for pf, c in cells.items()}
    for pf, c in trained.items():
        assert _digest(reader_snapshot(c)) == rhash[pf], \
            f"{pf}: the reader moved during training"

    # 5b. convergence gate. `--require-converged` was parsed and recorded and then never
    #     enforced, so an unconverged system's D_max was reported as valid -- and at that point
    #     the headline partly measures which profile trained further, not which retains longer.
    if not timing_only and getattr(a, "require_converged", True):
        nc = {pf: t for pf, t in train.items() if not t["converged"]}
        if nc:
            return {"seed": seed, "status": "not_converged",
                    "profiles_failed": sorted(nc), "train": train, "spread": spread,
                    "shared_scale": shared, "device_digest": dev,
                    "seconds": time.time() - t0}

    if timing_only:
        # A timing run must stay unscored: everything below this line touches test labels.
        return {"seed": seed, "status": "timing_only", "train": train,
                "spread": spread, "shared_scale": shared, "device_digest": dev,
                "seconds": time.time() - t0}

    # 5c. The two structural proofs, on the frozen system, recorded so the deposited file
    #     carries the evidence for the controls that are reported.
    gain_proof = {pf: prove_gain_only_affects_read(c, xte) for pf, c in trained.items()}
    for pf, p in gain_proof.items():
        assert p["written_state_identical"], (
            f"{pf}: the written state changed with the transient gain, so one write cache cannot "
            f"serve both the transient and the gain-zero condition")
        assert p["max_read_difference"] > 0, \
            f"{pf}: setting the transient gain to zero changed nothing in the read"
    probe_only = {pf: probe_only_control(c, yte, bs_cache, a.noise_reps, floor, cp)
                  for pf, c in trained.items()}
    for pf, p in probe_only.items():
        print(f"    [probe-only] {pf:<13} {p['acc']*100:6.2f}%  "
              f"(floor {floor*100:.2f}%, CP95 {cp*100:.2f}%)  at_chance={p['at_chance']}",
              flush=True)

    # 6. replay. Matched (train_profile == eval_kernel) is the primary diagonal; the
    #    off-diagonal is the declared substitution. Gain-zero is run once per system, because at
    #    Gain = 0 the read is I_dev and does not depend on the kernel.
    #
    #    The confirmation cohort adds two things. (i) a third evaluation kernel, `exp:23.4285`, matched to the
    #    implemented 12-mode mean rather than the analytic one -- evaluation-only, installed through
    #    this same swap path after the reader is frozen, so it inherits the network/reader/device
    #    invariance assertions and cannot reach training, calibration or the shared scale. (ii) The
    #    state-cleared and probe-only controls at the one declared positive delay.
    eval_kernels = EVAL_KERNELS if cohort == "B" else PROFILES
    rd = realised_delays(a.delays, a.dt)
    mem_steps = max(int(round(MEMORY_DELAY_S / a.dt)), 0)
    rows, currents = [], []
    for pf, c in trained.items():
        current = pf                                          # The kernel now installed
        for ek in eval_kernels:
            if current != ek:
                swap_kernel(c, ek, final_net[pf], rhash[pf], dev)
                current = ek
            assert active_kernel_is(c, ek), \
                f"{pf}: intended to evaluate on {ek} but the installed trace is not {ek}"
            zc = write_cache(c, xte, bs_cache)
            for (req, steps, real) in rd:
                assert net_digest(c) == final_net[pf], \
                    f"{pf}/eval={ek}/D={req}: network moved during replay"
                assert _digest(reader_snapshot(c)) == rhash[pf], \
                    f"{pf}/eval={ek}/D={req}: reader moved during replay"
                acc, reps, ties = evaluate_cached(c, zc, yte, steps, bs_cache, a.noise_reps)
                rows.append({"seed": seed, "cohort": cohort, "train_profile": pf,
                             "eval_kernel": ek, "condition": "transient",
                             "matched": bool(ek == pf),
                             "D_requested": req, "hold_steps": steps, "D_realised": real,
                             "acc": acc, "reps": reps, "ties": ties})
            if cohort == "B":
                # The functional-memory controls, at the one declared positive delay. Both are
                # scored against the real labels through the same read path as `transient`, so the
                # only difference is the state itself.
                # state_cleared writes normally and zeroes the held tensor; probe_only never writes
                # at all. Different paths on purpose, so their equality is measured, not assumed.
                zc_po = probe_only_cache(c, xte, bs_cache)
                for cond, cache, kw in (("state_cleared", zc, {"clear_state": True}),
                                        ("probe_only", zc_po, {})):
                    acc, reps, ties = evaluate_cached(c, cache, yte, mem_steps, bs_cache,
                                                      a.noise_reps, **kw)
                    rows.append({"seed": seed, "cohort": cohort, "train_profile": pf,
                                 "eval_kernel": ek, "condition": cond,
                                 "matched": bool(ek == pf),
                                 "D_requested": MEMORY_DELAY_S, "hold_steps": mem_steps,
                                 "D_realised": mem_steps * a.dt,
                                 "acc": acc, "reps": reps, "ties": ties})
                # Pre-spike currents, so state-cleared vs gain-zero non-equivalence is evidenced
                # where it actually lives. Both conditions score exactly 1/n_classes, so accuracy
                # cannot distinguish them; the probe re-charges a cleared state while gain = 0
                # Suppresses the trace outright.
                currents.append({
                    "seed": seed, "train_profile": pf, "eval_kernel": ek,
                    "hold_steps": mem_steps,
                    "transient": prespike_currents(c, zc, mem_steps),
                    "state_cleared": prespike_currents(c, zc, mem_steps, clear_state=True),
                    "gain_zero": prespike_currents(c, zc, mem_steps, gain=0.0)})
            if ek == pf:
                # Gain-zero ablation of this system, on its own cache. Kernel-independent.
                c.vs.gain = 0.0
                for (req, steps, real) in rd:
                    acc, reps, ties = evaluate_cached(c, zc, yte, steps, bs_cache,
                                                      a.noise_reps)
                    rows.append({"seed": seed, "cohort": cohort, "train_profile": pf,
                                 "eval_kernel": ek, "condition": "gain_zero",
                                 "matched": True, "kernel_independent": True,
                                 "D_requested": req, "hold_steps": steps, "D_realised": real,
                                 "acc": acc, "reps": reps, "ties": ties})
                c.vs.gain = c.gain_nominal
        # Leave the system on its own kernel
        if current != pf:
            swap_kernel(c, pf, final_net[pf], rhash[pf], dev)
            current = pf
        assert active_kernel_is(c, pf)
        n_t = sum(1 for r in rows if r["train_profile"] == pf
                  and r["condition"] == "transient")
        print(f"    [replay] {pf:<13} {n_t} transient cells "
              f"({len(eval_kernels)} eval kernels x {len(rd)} delays) + {len(rd)} gain-zero"
              + (f" + {2 * len(eval_kernels)} controls at D={mem_steps * a.dt:.4f}s"
                 if cohort == "B" else ""),
              flush=True)

    return {"seed": seed, "status": "ok", "train": train, "spread": spread,
            "shared_scale": shared, "calib_indices": [int(i) for i in cal_idx],
            "operating_point": {pf: {"count_mean": c.op_count_mean,
                                     "count_sd": c.op_count_sd,
                                     "A_mean": float(c.A.mean().item()),
                                     "C_mean": float(c.C.mean().item()),
                                     "R": int(c.R)} for pf, c in trained.items()},
            "device_digest": dev, "reader_hash": rhash,
            "net_hash_initial": init_net, "net_hash_final": final_net,
            "bias_row_gating": gating, "gain_only_read_proof": gain_proof,
            "probe_only_control": probe_only, "rows": rows,
            # Cohort/provenance, so a merged archive can keep the two cohorts apart and can say
            # which arms were trained rather than leaving it to be inferred from what is present.
            "cohort": cohort, "trained_profiles": list(tp),
            "eval_kernels": list(eval_kernels),
            "memory_delay_s": mem_steps * a.dt, "memory_hold_steps": mem_steps,
            "prespike_currents": currents,
            "kernel_realised": {
                pf: {"mode_taus": [float(x) for x in c.vs.trace.mode_taus],
                     "mode_weights": [float(x) for x in c.vs.trace.weights],
                     "analytic_mean_lifetime": float(c.vs.trace.mean_lifetime),
                     "implemented_mean_lifetime": implemented_mean_lifetime(c.vs.trace),
                     "gain": float(c.vs.gain), "k": int(c.vs.trace.k),
                     "mode_r2": float(getattr(c.vs.trace, "mode_r2", float("nan")))}
                for pf, c in trained.items()},
            "state_age_span_s": state_age_span(int(xte.shape[0]), int(a.probe_steps), float(a.dt)),
            "seconds": time.time() - t0}


ARCH = {"mcsnn": {"force_dense": False, "label": "TemporalMCSNN"},
        "msnn":  {"force_dense": True,  "label": "TemporalMSNN"}}

#: The declared protocol for this study, owned here rather than inherited from the parser.
#:
#: why this exists. netbench's defaults are a different campaign's protocol, and five of them
#: diverge from this design: an 8-step probe (that value belongs to the analogue retention
#: records; the archived spiking records use 12), a 40-epoch cap against a design that needs 600
#: because the comparable fixed-reader run reached best_epoch 337, patience 8 against 25, and
#: 1200/1000 samples against the declared 5,000 development / 2,000 test. Launching with the
#: defaults would have run a visibly weaker protocol and reported it as this one -- exactly the
#: failure `analog_replay.apply_archived_protocol` exists to prevent, where inheriting
#: `--epochs 40` in place of the recorded 250 would have replaced the study being corrected.
#:
#: Anything passed explicitly on the command line wins and is reported as an override, so a
#: deliberate smoke run is still possible and still legible in the record.
PROTOCOL = {"probe_steps": 12, "epochs": 600, "patience": 25, "n_train": 5000, "n_test": 2000,
            "noise_reps": 3, "bs": 64, "lr": 0.002, "val_frac": 0.2, "dmax_frac": 0.75,
            "noise": 0.05, "gate": 1, "require_converged": 1,
            "delays": [0.0, 2.0, 4.0, 8.0, 16.0, 23.0, 32.0, 45.0, 64.0, 90.0, 128.0,
                       180.0, 226.0]}


def apply_protocol(a, explicit: set) -> dict:
    """Fill every un-passed protocol flag from :data:`PROTOCOL`; report applied and overridden."""
    applied, overridden = {}, {}
    for k, v in PROTOCOL.items():
        if not hasattr(a, k):
            continue
        if k in explicit:
            if getattr(a, k) != v:
                overridden[k] = (v, getattr(a, k))
            continue
        setattr(a, k, v)
        applied[k] = v
    # The shared scale is derived per seed from both profiles' spreads; a forced global scale
    # would silently replace that rule with a fixed single-value convention, 246.5243.
    assert not float(getattr(a, "scale_force", 0.0) or 0.0), (
        "--scale-force is incompatible with this design: the shared scale is derived per seed "
        "as max(spread_kww, spread_exp) on training-only indices")
    return {"applied": applied, "overridden": overridden}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mine, keep = {}, []
    i = 0
    while i < len(argv):
        t = argv[i]
        if t in ("--arch", "--n-seeds", "--timing-only", "--cohort"):
            mine[t.lstrip("-").replace("-", "_")] = argv[i + 1]
            i += 2
            continue
        if t == "--dry-run":
            mine["dry_run"] = "1"
            i += 1
            continue
        keep.append(t)
        i += 1
    arch = mine.get("arch", "mcsnn")
    assert arch in ARCH, f"--arch must be one of {sorted(ARCH)}"
    n_seeds = int(mine.get("n_seeds", 5))
    timing_only = int(mine.get("timing_only", 0))
    cohort = mine.get("cohort", "A").upper()
    assert cohort in ("A", "B"), f"--cohort must be A or B, got {cohort!r}"
    # The confirmation cohort trains the ITO arm only. The exponential arm is still instantiated
    # and calibrated, because the shared scale is max(s_kww, s_exp) and needs both noiseless D=0
    # Spreads; it is simply never trained and never replayed. The discovery cohort trains both.
    train_profiles = ("kww",) if cohort == "B" else PROFILES

    a = NB.parse_args(keep)
    assert a.readout == "spiking", "this is a spiking-readout experiment"
    a.arms = [s for s in str(a.arms).split(",") if s]
    a.force_dense = ARCH[arch]["force_dense"]
    # Which protocol flags the caller actually passed, so PROTOCOL fills only the rest.
    explicit = {t.lstrip("-").replace("-", "_") for t in keep if t.startswith("--")}
    proto = apply_protocol(a, explicit)
    a.protocol = proto
    seeds = [a.seed0 + k for k in range(n_seeds)]

    rd = realised_delays(a.delays, a.dt)
    # The banner must count what the driver actually runs -- the crossed 2x2, not the diagonal.
    # Counting the diagonal instead gives 2 caches / 52 cells / 104 evaluations per seed
    # against an actual 4 / 78 / 156, which reads as a smaller campaign than the one being
    # launched and puts the cost projection out by 50% on replay.
    #
    # It must also be cohort-aware. The confirmation cohort trains one arm and replays three
    # kernels, so reusing the discovery cohort's shape here would report a campaign this run is
    # not performing.
    eks = EVAL_KERNELS if cohort == "B" else PROFILES
    n_sys = n_seeds * len(train_profiles)                        # Trained systems
    n_cache = n_sys * len(eks)                                   # One per (system, eval kernel)
    n_transient = n_sys * len(eks) * len(rd)
    n_gz = n_sys * len(rd)                                       # Once per system
    n_diag = n_sys * len(rd)                                     # The primary diagonal alone
    n_ctrl = n_sys * len(eks) * 2 if cohort == "B" else 0        # State-cleared + probe-only
    n_cells = n_transient + n_gz + n_ctrl
    print("=" * 100)
    print(f"PROFILE-MATCHED SPIKING  {ARCH[arch]['label']}  {a.dataset}  COHORT {cohort}")
    print(f"  trained profiles {list(train_profiles)}   eval kernels {list(eks)}   seeds {seeds}")
    print(f"  volatile layer = class-output synapse; probe amplitude 1; R={a.probe_steps}")
    print(f"  work: {n_sys} trainings, {n_cache} write caches, {n_cells} condition cells "
          f"({n_transient} transient, of which {n_diag} are the primary diagonal; "
          f"+ {n_gz} gain-zero, once per system"
          + (f"; + {n_ctrl} state-cleared/probe-only at D={MEMORY_DELAY_S} s" if n_ctrl else "")
          + f"), {n_cells * a.noise_reps} stochastic evaluations")
    print(f"  epochs<={a.epochs} patience={a.patience} bs={a.bs} lr={a.lr} "
          f"n_train={a.n_train} n_test={a.n_test} noise_reps={a.noise_reps}")
    if proto["applied"]:
        print("  protocol applied from PROTOCOL (this study's own, not the parser defaults): "
              + "  ".join(f"{k}={v}" for k, v in sorted(proto["applied"].items())
                          if k != "delays"))
    for k, (want, got) in sorted(proto["overridden"].items()):
        print(f"  [OVERRIDE] {k}: protocol {want!r} -> given {got!r}")
    print(f"  realised delays: "
          f"{', '.join(f'{r[0]:g}->{r[2]:.2f}' for r in rd[:5])} ...")
    if timing_only:
        print(f"  *** TIMING-ONLY: {timing_only} epochs, NO accuracy scoring ***")
    print("=" * 100)
    if mine.get("dry_run"):
        print("\n--dry-run: nothing executed")
        return 0

    data = NB.load_flat(a.dataset, a.n_train, a.n_test)
    _, _, _, yte, _, _, ncls, _ = data
    floor, _hist = NB.empirical_floor(yte, ncls)
    cp95 = NB.cp_upper(int(round(floor * len(yte))), len(yte))
    print(f"  empirical floor {floor*100:.2f}%   CP95 upper bound {cp95*100:.2f}%")
    out = {"driver": "tools/profile_matched.py", "arch": arch,
           "floor": float(floor), "cp95": float(cp95), "ncls": int(ncls),
           "label": ARCH[arch]["label"], "dataset": a.dataset,
           "profiles": list(PROFILES), "seeds": seeds,
           "cohort": cohort, "trained_profiles": list(train_profiles),
           "eval_kernels": list(EVAL_KERNELS if cohort == "B" else PROFILES),
           "exp_mode_mean_tau": EXP_MODE_MEAN_TAU,
           "memory_delay_s": MEMORY_DELAY_S,
           # Declared up front, so a seed lost to a calibration or convergence failure cannot
           # let a narrowed set be reported as the declared one.
           "seeds_declared": list(seeds),
           "delays_requested": [r[0] for r in rd], "hold_steps": [r[1] for r in rd],
           "delays_realised": [r[2] for r in rd],
           "args": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                    for k, v in vars(a).items()},
           "timing_only": timing_only, "seed_records": []}
    for s in seeds:
        print(f"\n=== seed {s} ===", flush=True)
        rec = run_seed(a, data, s, timing_only=timing_only,
                       cohort=cohort, train_profiles=train_profiles)
        out["seed_records"].append(rec)
        print(f"    status={rec['status']}  {rec.get('seconds', 0):.1f}s", flush=True)

    dest = Path(a.out if str(a.out).startswith("outputs/")
                else f"outputs/publication/profile_matched_{arch}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dest, "w"), indent=1, default=str)
    print(f"\n  wrote {dest}")
    tr = [t["seconds"] for r in out["seed_records"] if "train" in r
          for t in r["train"].values()]
    if tr:
        print(f"  MEASURED one training: mean {np.mean(tr):.1f} s  "
              f"min {np.min(tr):.1f}  max {np.max(tr):.1f}  (n={len(tr)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ===========================================================================
# Analysis -- declared, per architecture, never pooled
# ===========================================================================
def _curve(rows, floor, cp, realised, train, ev, cond, seed):
    """Noise repetitions averaged within the seed, ordered by realised delay."""
    sel = {r["D_realised"]: float(np.mean(r["reps"])) for r in rows
           if r["train_profile"] == train and r["eval_kernel"] == ev
           and r["condition"] == cond and r["seed"] == seed}
    return [sel[d] for d in realised]


def cell_dmax(rows, floor, cp, realised, train, ev, cond, seed, frac=0.75):
    """``(D_max, censored, a0)`` for one cell, on the realised delays.

    ``dmax_interp`` already fits the non-increasing isotonic curve, takes the ceiling as its
    value at ``delays[0]`` -- i.e. this system's own zero-delay performance -- returns 0.0
    when ``a0`` fails the chance gate, and flags a criterion never crossed as censored.
    """
    c = _curve(rows, floor, cp, realised, train, ev, cond, seed)
    d, cens = A.dmax_interp(realised, list(c), floor, frac, cp=cp)
    return float(d), bool(cens), float(c[0])


def analyse(path, frac=None):
    """Every declared quantity for one architecture's result file.

    ``frac`` defaults to the criterion the run recorded, not to a literal restated here. It was
    hardcoded to 0.75 while ``--dmax-frac`` sat in ``args`` being ignored, so analysing a run
    launched at any other criterion would have silently reported it at 0.75.
    """
    d = json.load(open(path))
    if frac is None:
        frac = float(d.get("args", {}).get("dmax_frac", 0.75) or 0.75)
    floor, cp = d["floor"], d["cp95"]
    realised = d["delays_realised"]
    seeds = [r["seed"] for r in d["seed_records"] if r["status"] == "ok"]
    rows = [x for r in d["seed_records"] if r["status"] == "ok" for x in r["rows"]]
    P0, P1 = PROFILES                                    # kww, exp_meanlife

    cells, gates = {}, {}
    for tr in PROFILES:
        for ev in PROFILES:
            dm, cn, a0 = [], [], []
            for s in seeds:
                v, c, a = cell_dmax(rows, floor, cp, realised, tr, ev, "transient", s, frac)
                dm.append(v); cn.append(c); a0.append(a)
            cells[(tr, ev)] = np.array(dm)
            # A non-finite D_max is a hard failure, not a missing observation. `NB.score`
            # returns NaN on any non-finite row, which propagates through the curve into
            # `dmax_interp`. Left unchecked it reached `student_t_ci`, which drops non-finite
            # entries -- so a five-seed record silently became a four-seed interval, built with
            # the wrong t multiplier and published as five seeds with nothing in the file saying
            # so. It has to be its own gate, and `a0` has to be finite to be above chance.
            gates[(tr, ev)] = {
                "above_chance_all_seeds": bool(all(np.isfinite(x) and x > cp for x in a0)),
                "uncensored_all_seeds": bool(not any(cn)),
                "all_dmax_finite": bool(np.all(np.isfinite(dm))),
                "n_nonfinite_dmax": int(np.sum(~np.isfinite(dm))),
                "a0": a0, "censored": cn}
    # Gain-zero, once per system, must give D_max = 0 for every seed
    gz = {}
    for tr in PROFILES:
        vals = [cell_dmax(rows, floor, cp, realised, tr, tr, "gain_zero", s, frac)[0]
                for s in seeds]
        gz[tr] = {"dmax": vals, "all_zero": bool(all(v == 0.0 for v in vals))}

    def paired(x, y):
        """Paired difference across seeds, with ``resolved`` meaning what it says.

        Three ways this read 'resolved' when nothing was resolved, all reproduced:

        * a NaN interval satisfied ``(lo > 0) == (hi > 0)`` -- both comparisons are False -- so a
          single seed printed ``ci95 [NaN, NaN], resolved True``;
        * a zero-width interval ``[0.0, 0.0]`` from two identical seeds reported ``resolved
          True`` with ``sign 0``, i.e. a resolved effect of exactly no effect;
        * ``np.sign`` on an all-NaN difference vector propagated NaN into an ``int`` field.

        ``resolved`` now requires a finite interval that excludes zero, and the number of seeds
        actually contributing is recorded so a shrunken n cannot pass as the declared one.
        """
        dd = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
        finite = np.isfinite(dd)
        m, lo, hi = A.student_t_ci(dd)
        ok = bool(finite.all() and np.isfinite([m, lo, hi]).all())
        resolved = bool(ok and ((lo > 0 and hi > 0) or (lo < 0 and hi < 0)))
        return {"per_seed": [float(v) for v in dd], "mean": float(m),
                "ci95": [float(lo), float(hi)],
                "n_seeds": int(dd.size), "n_finite": int(finite.sum()),
                "all_finite": ok,
                "resolved": resolved,
                "sign": int(np.sign(m)) if np.isfinite(m) else 0}

    # Every cell entering a reported quantity must pass its own gates, `all_dmax_finite`
    # included -- see the note where the gates are built.
    def cell_ok(*keys):
        return bool(all(gates[k]["above_chance_all_seeds"]
                        and gates[k]["uncensored_all_seeds"]
                        and gates[k]["all_dmax_finite"] for k in keys))

    # The declared seed count must be the count actually contributing. A record whose seeds
    # dropped out to calibration or convergence failures is reported, not quietly narrowed.
    n_declared = len(d["seeds_declared"]) if "seeds_declared" in d else len(seeds)
    full_seed_set = bool(len(seeds) == n_declared)

    # Primary: the diagonal
    primary = paired(cells[(P0, P0)], cells[(P1, P1)])
    primary["valid"] = bool(cell_ok((P0, P0), (P1, P1))
                            and gz[P0]["all_zero"] and gz[P1]["all_zero"]
                            and primary["all_finite"] and full_seed_set)
    # Crossed: one delta per training background, within its own row.
    #
    # The gain-zero ablation gates this arm too. It was on `primary["valid"]` only, so a system
    # whose transient-removed condition still showed retention -- netbench's own "fix the
    # benchmark before reading anything else" condition -- could still print a valid crossed
    # directional claim. A substitution effect measured on a system that does not depend on its
    # transient is not a substitution effect.
    delta = {}
    for tr in PROFILES:
        delta[tr] = paired(cells[(tr, P0)], cells[(tr, P1)])
        delta[tr]["valid"] = bool(cell_ok((tr, P0), (tr, P1))
                                  and gz[tr]["all_zero"]
                                  and delta[tr]["all_finite"] and full_seed_set)
    inter = paired(delta[P0]["per_seed"], delta[P1]["per_seed"])

    # The declared reading of the crossed arm
    both_ok = delta[P0]["valid"] and delta[P1]["valid"]
    both_res = delta[P0]["resolved"] and delta[P1]["resolved"]
    same_sign = delta[P0]["sign"] == delta[P1]["sign"]
    if not both_ok:
        verdict = "invalid: a crossed cell failed its gate"
    elif not both_res:
        verdict = "unresolved in at least one training background: no directional claim"
    elif same_sign:
        verdict = ("common directional claim VALID"
                   + ("; interaction resolved, so its magnitude is background-dependent"
                      if inter["resolved"] else ""))
    else:
        verdict = "opposite signs: NO common claim; report the two effects separately"

    return {"arch": d["arch"], "label": d["label"], "seeds": seeds, "frac": frac,
            "n_seeds_contributing": len(seeds), "n_seeds_declared": n_declared,
            "full_seed_set": full_seed_set,
            "seed_status": {str(r["seed"]): r["status"] for r in d["seed_records"]},
            "floor": floor, "cp95": cp,
            "dmax": {f"train={t}|eval={e}": [float(v) for v in cells[(t, e)]]
                     for t, e in cells},
            "gates": {f"train={t}|eval={e}": gates[(t, e)] for t, e in gates},
            "gain_zero": gz, "primary_delta_dmax": primary,
            "crossed_delta": {t: delta[t] for t in delta},
            "interaction": inter, "crossed_verdict": verdict}


# ===========================================================================
# Confirmation-cohort analysis -- never pooled with the discovery cohort
# ===========================================================================
def analyse_cohort_b(path, frac=None):
    """Every declared confirmation-cohort quantity for one architecture.

    It trains the ITO arm only, so there is no 2x2 and no profile-aware diagonal: the row is
    one frozen ITO-configured system replayed under three kernels. That gives two estimands, kept
    apart because they answer different questions:

    * ``delta_analytic`` = D_max(ITO) - D_max(exp_meanlife), the primary, matched to the analytic
      KWW mean lifetime. A negative value means ITO provides less usable delay.
    * ``delta_mode``     = D_max(ITO) - D_max(exp:23.4285), the implemented-mean sensitivity.

    The sensitivity gate separates shape evidence from direction evidence. A resolved non-zero
    effect in either direction establishes that scalar lifetime is insufficient; only a negative
    interval also establishes that the penalty direction is robust. A positive sensitivity would
    localise the direction to the analytic-mean comparator without touching that inference.

    Functional memory is read at the one declared positive delay, and the controls are required
    to fail the chance gate rather than merely to return zero.
    """
    d = json.load(open(path))
    if frac is None:
        frac = float(d.get("args", {}).get("dmax_frac", 0.75) or 0.75)
    floor, cp = d["floor"], d["cp95"]
    realised = d["delays_realised"]
    declared = sorted(d.get("seeds_declared", d["seeds"]))
    ok = [r for r in d["seed_records"] if r["status"] == "ok"]
    seeds = [r["seed"] for r in ok]
    rows = [x for r in ok for x in r["rows"]]
    P0 = PROFILES[0]                                   # The only trained profile: kww

    # Which declared seeds dropped out, and why. Reported, never silently narrowed.
    excluded = {r["seed"]: r["status"] for r in d["seed_records"] if r["status"] != "ok"}
    full_seed_set = bool(sorted(seeds) == declared)

    dmax, a0 = {}, {}
    for ek in d.get("eval_kernels", list(EVAL_KERNELS)):
        vals, cens, zero = [], [], []
        for s in seeds:
            v, c, a = cell_dmax(rows, floor, cp, realised, P0, ek, "transient", s, frac)
            vals.append(v); cens.append(c); zero.append(a)
        dmax[ek] = np.asarray(vals, dtype=float)
        a0[ek] = {"a0": zero, "censored": cens,
                  "above_chance_all_seeds": bool(all(np.isfinite(x) and x > cp for x in zero)),
                  "uncensored_all_seeds": bool(not any(cens)),
                  "all_dmax_finite": bool(np.all(np.isfinite(vals)))}

    def paired(x, y):
        dd = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
        m, lo, hi = A.student_t_ci(dd)
        finite = np.isfinite(dd)
        okf = bool(finite.all() and np.isfinite([m, lo, hi]).all())
        return {"per_seed": [float(v) for v in dd], "mean": float(m),
                "ci95": [float(lo), float(hi)],
                "n_seeds": int(dd.size), "n_finite": int(finite.sum()), "all_finite": okf,
                "resolved": bool(okf and ((lo > 0 and hi > 0) or (lo < 0 and hi < 0))),
                "n_negative": int((dd < 0).sum()), "sign": int(np.sign(m)) if np.isfinite(m) else 0}

    def gate(*keys):
        return bool(all(a0[k]["above_chance_all_seeds"] and a0[k]["uncensored_all_seeds"]
                        and a0[k]["all_dmax_finite"] for k in keys))

    ek_exp, ek_mode = PROFILES[1], EXP_MODE_MEAN
    primary = paired(dmax[P0], dmax[ek_exp])
    primary["valid"] = bool(gate(P0, ek_exp) and primary["all_finite"] and full_seed_set)
    primary["comparator"] = ek_exp
    primary["comparator_note"] = "matched to the ANALYTIC KWW mean lifetime, 23.0323 s"

    sens = paired(dmax[P0], dmax[ek_mode]) if ek_mode in dmax else None
    if sens is not None:
        sens["valid"] = bool(gate(P0, ek_mode) and sens["all_finite"] and full_seed_set)
        sens["comparator"] = ek_mode
        sens["comparator_note"] = (f"matched to the IMPLEMENTED 12-mode mean lifetime, "
                                   f"{EXP_MODE_MEAN_TAU} s (+1.72 % on the analytic value)")
        lo, hi = sens["ci95"]
        if not sens["resolved"]:
            sens["conclusion"] = ("the exact implemented-mean effect is UNRESOLVED -- the spine and "
                                  "contribution point 3 must be qualified as unresolved at exact "
                                  "implemented-mean matching")
        elif hi < 0:
            sens["conclusion"] = ("scalar lifetime is insufficient AND the negative direction is "
                                  "robust to the mode approximation")
        else:
            sens["conclusion"] = ("scalar lifetime is insufficient, but the penalty DIRECTION is "
                                  "comparator-sensitive: it does not survive exact "
                                  "implemented-mean matching")

    # Functional memory and the controls, at the one declared positive delay.
    md = d.get("memory_delay_s", MEMORY_DELAY_S)
    def at_memory(cond, ek):
        out = {}
        for s in seeds:
            hit = [x for x in rows if x["seed"] == s and x["condition"] == cond
                   and x["eval_kernel"] == ek
                   and abs(float(x["D_realised"]) - md) < 1e-6]
            if hit:
                out[s] = float(np.mean(hit[0]["reps"]))
        return out
    mem = at_memory("transient", P0)
    controls = {cond: at_memory(cond, P0) for cond in ("state_cleared", "probe_only")}
    gz_mem = at_memory("gain_zero", P0)
    memory = {
        "delay_s": md, "cp95": cp, "floor": floor,
        "transient_acc": mem,
        "above_chance_all_seeds": bool(mem and all(v > cp for v in mem.values())),
        "controls": controls,
        "gain_zero": gz_mem,
        "controls_fail_chance_gate": bool(
            all(v <= cp for c in controls.values() for v in c.values())
            and all(v <= cp for v in gz_mem.values())),
        "state_cleared_equals_probe_only": bool(
            controls["state_cleared"] and
            controls["state_cleared"] == controls["probe_only"]),
    }

    return {"arch": d["arch"], "label": d["label"], "cohort": d.get("cohort", "B"),
            "frac": frac, "floor": floor, "cp95": cp,
            "seeds_declared": declared, "seeds_contributing": seeds,
            "seeds_excluded": excluded, "full_seed_set": full_seed_set,
            "trained_profiles": d.get("trained_profiles"),
            "eval_kernels": d.get("eval_kernels"),
            "dmax": {k: [float(x) for x in v] for k, v in dmax.items()},
            "gates": a0,
            "delta_analytic": primary, "delta_mode": sens,
            "memory": memory}
