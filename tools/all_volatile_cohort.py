#!/usr/bin/env python3
"""An all-layer volatile TemporalMCSNN, for the feasibility cohort.

What this is for, and what it cannot support. The substitution experiment makes exactly one layer
volatile, so that substituting the decay profile can be attributed to the profile. This cell makes
every memristive layer volatile and trains from initialisation with the measured KWW dynamics
active. It therefore answers a different question -- whether such a network is trainable at all,
and whether the delayed decision draws on state at more than one depth -- and it cannot support a
KWW-versus-exponential shape attribution, because its weights are KWW-adapted. That attribution
stays with the substitution experiment.

Read mode: global non-writing read. Probing is input-only. Activity propagates normally, each
layer senses its own propagated input, and every volatile layer receives zero drive, so states
decay but are never recharged. That is the separation the model already assumes between sensing
voltage and state-writing drive, and it is the same mechanism the single-layer read uses; if it
were not physically available, the single-layer non-disturbing probe would need the same
qualification. No mid-network probe is injected, because none can be.

The write phase cannot skip its output here, and that is the dominant cost. With one volatile
layer, ``compute_out=False`` makes a write free: the state update carries no weights, so a
discarded output contributes nothing. With every layer volatile, conv1's output is conv2's input,
so each of the T write frames is a full forward pass through all three volatile layers. The cell
reports that cost rather than leaving it to be discovered.

Attribution is by snapshot and restore. Every layer's end-of-hold state is captured, and restored
before each intervention, so conditions are independent rather than cumulative. Clearing a layer
individually tests its necessity; preserving one while clearing the others tests its sufficiency.
"Distributed" requires at least two layers to show a causal contribution -- one layer carrying
everything is single-site retention with volatile hardware attached elsewhere.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import netbench as NB                                    # Noqa: E402
import profile_matched as PM                             # Noqa: E402
from mnn_torch.volatile import ConvVolatileSynapse        # Noqa: E402
from mnn_torch.volatile import VolatileSynapse             # Noqa: E402
from mnn_torch.networks import MemristiveConv2d                      # Noqa: E402
from mnn_torch.devices import single_nonzero_value                   # Noqa: E402



# ===========================================================================
# Per-layer calibration
# ===========================================================================
def _stats(t):
    """Per-unit mean and spread of a pre-LIF tensor, flattened over batch and space."""
    flat = t.detach().transpose(0, 1).reshape(t.shape[1], -1) if t.dim() > 2 else \
        t.detach().transpose(0, 1)
    return flat.mean(1), flat.std(1).clamp_min(1e-8)


class LayerCalibrationMixin:
    #: target fraction of units above threshold after calibration
    CAL_FIRE = 0.15

    """A frozen, label-free affine per volatile layer, so its output reaches the next LIF in range.

    Why this is needed at all, and why the reported study does not need it. The trace multiplies
    each device's current by ``1 + gain*q`` with ``gain = (1-rho)/rho = 17.83`` from the measured
    floor ratio, and ``q`` exceeds 1 because it accumulates across the write frames. measured on
    the all-layer convolutional network: conv1 applies a mean factor of 30, conv2 of 111, fc1 of
    36. The reported study puts its one volatile layer directly in front of a calibrated reader
    (``mu``, ``A``, ``C`` and a shared scale) which absorbs exactly this, but there is no
    equivalent between layers -- so conv2's output arrives about 111x off-scale and the next LIF
    saturates. Measured consequence: the all-layer convolutional network sits at 9.67% against a
    10% chance rate, flat from epoch 0, i.e. dead before optimisation starts.

    What is fitted, and why it is label-free. For each volatile layer, the pre-LIF output is
    measured twice on the same unlabelled inputs: once with the trace suppressed (``gain = 0``,
    which is exactly the ordinary non-volatile layer) and once with it active. The affine that
    maps the second onto the first's per-unit mean and spread is stored and frozen. No labels are
    used and no target accuracy is involved; the reference is the network's own non-volatile
    statistics.

    It is fitted before training, which differs from the reported order. There, calibration comes
    after training because the weights are mapped in already trained. Here training happens with
    the kernel active, so a network that cannot pass signal cannot be trained at all: calibration
    has to precede it. The weights then move under a fixed calibration, which is a real
    limitation and is reported as one rather than hidden.
    """

    def calibrate_sequential(self, xs, tag=""):
        """Fit layer by layer, freezing each before the next is measured, on the probe path.

        Why sequentially. Calibrating conv1 changes what conv2 receives, so a joint fit would
        measure conv2 against an input that no longer exists once conv1 is corrected. Each layer
        is therefore fitted with ``self.cal`` already set for the layers upstream of it.

        Why on the probe path. The delayed decision is read through the uniform probe with a
        non-writing read, not through the write frames. Fitting on the write phase calibrates the
        wrong distribution -- measured symptom: 75% of conv1 units firing on every probe tick, a
        saturated and spatially constant code.

        The target for each layer is its own output with the trace suppressed, given upstream
        already corrected -- i.e. the ordinary non-volatile layer in the network it now sits in.
        Label-free throughout.
        """
        # The target is not the non-volatile layer. On the probe path, suppressing the trace
        # leaves a uniform input driving a fixed layer, so its output is identical for every
        # sample -- zero sample variance, which is exactly the probe-only control being at
        # Chance. Matching that reference is therefore degenerate: measured spread ratios of
        # 3.7e9, and a transform that collapsed every unit onto a constant.
        #
        # The target is instead the one the reported reader uses: standardise per unit, then
        # place the firing fraction. A LIF fed a standardised signal fires when it crosses
        # threshold, so the offset is chosen from the empirical quantile to put a stated
        # fraction of units above it. Label-free, and it targets the thing that was actually
        # broken -- 75% of conv1 units firing on every tick.
        n = len(self.synapses)
        self.cal = [None] * n
        report = []
        for i in range(n):
            ma, sa = self._probe_prelif(xs, i)
            thr = float(getattr(self.net.lif1, "threshold", 1.0))
            raw = self._probe_prelif_raw(xs, i)                  # Standardised sample
            zstd = ((raw - ma.view(self._bshape(raw, ma))) /
                    sa.view(self._bshape(raw, sa))).flatten()
            q = torch.quantile(zstd, 1.0 - self.CAL_FIRE)
            b = thr - float(q)
            st = torch.ones_like(sa)
            mt = torch.full_like(ma, b)
            self.cal[i] = (ma, sa, st, mt)
            report.append({"layer": self.LAYERS[i], "offset": b,
                           "raw_spread": float(sa.mean())})
        return report

    def calibrate_layers(self, xs):
        gains = [s.gain for s in self.synapses]
        for s in self.synapses:
            s.gain = 0.0
        target = self._collect_prelif(xs)          # The ordinary, non-volatile statistics
        for s, g in zip(self.synapses, gains):
            s.gain = g
        actual = self._collect_prelif(xs)          # What the volatile layers actually emit
        self.cal = [(ma, sa, st, mt) for (mt, st), (ma, sa) in zip(target, actual)]
        return [{"layer": n, "gain_seen": float((sa / st).mean())}
                for n, (ma, sa, st, mt) in zip(self.LAYERS, self.cal)]

    @staticmethod
    def _bshape(h, v):
        return [1, -1] + [1] * (h.dim() - 2)

    def _apply_cal(self, h, i):
        cal = getattr(self, "cal", None)
        if not cal or i >= len(cal) or cal[i] is None:
            return h
        ma, sa, st, mt = cal[i]
        shape = [1, -1] + [1] * (h.dim() - 2)
        return (h - ma.view(shape)) / sa.view(shape) * st.view(shape) + mt.view(shape)


class AllVolatileMCSNN(LayerCalibrationMixin, PM.OutputVolatileCell):
    """Conv1, conv2 and fc1 all volatile; three explicit states threaded through the network."""

    LAYERS = ("conv1", "conv2", "fc1")

    def __init__(self, arm, n_in, ncls, a, seed, **kw):
        # ``nat`` and ``delays`` are keywords on SpikingCell; the sixth positional slot is
        # ``gain_override``. Passing nat positionally silently set the gain to a tuple.
        super().__init__(arm, n_in, ncls, a, seed, **kw)
        net = self.net
        for name in ("conv1", "conv2"):
            m = getattr(net, name)
            if not isinstance(m, MemristiveConv2d):
                raise AssertionError(
                    f"{name} is {type(m).__name__}, not MemristiveConv2d -- this cell needs a "
                    f"config WITHOUT conv_ideal, or there is nothing to make volatile")
        prof = self.vs.profile
        mk = dict(k=self.vs.k, dt=self.vs.trace.dt, rho=self.vs.rho,
                  polarity=self.vs.polarity,
                  span_decades=tuple(self.args.span),
                  tmax_tau=self.vs.trace.tmax_tau if hasattr(self.vs.trace, "tmax_tau") else 21.0)
        self.cvs1 = ConvVolatileSynapse(net.conv1, prof, **mk)
        self.cvs2 = ConvVolatileSynapse(net.conv2, prof, **mk)
        self.synapses = (self.cvs1, self.cvs2, self.vs)
        self.write_forwards = 0            # Measured cost, not asserted

    # -- state -------------------------------------------------------------
    def init_states(self, B):
        return [s.init_state(B) for s in self.synapses]

    def hold_all(self, zs, seconds):
        return [s.hold(z, seconds) for s, z in zip(self.synapses, zs)]

    def snapshot(self, zs):
        """Detached clones, so an intervention cannot write back into the snapshot."""
        return [z.detach().clone() for z in zs]

    def restore(self, snap):
        return [z.clone() for z in snap]

    def clear(self, zs, which=None):
        """Zero the named layers' states. ``which=None`` clears all of them."""
        names = set(self.LAYERS if which is None else which)
        return [torch.zeros_like(z) if n in names else z
                for n, z in zip(self.LAYERS, zs)]

    def preserve_only(self, zs, name):
        """Keep one layer's state, clear the others -- the sufficiency condition."""
        return self.clear(zs, which=[n for n in self.LAYERS if n != name])

    # -- forward -----------------------------------------------------------
    def _propagate(self, x_frame, zs, *, no_write):
        """One pass: conv1 -> lif1 -> conv2 -> lif2 -> fc1, carrying all three states."""
        net = self.net
        z1, z2, z3 = zs
        # Pool before the LIF, matching TemporalMCSNN.forward:
        #   Cur = F.max_pool2d(conv(x), pool); spk, mem = lif(cur, mem)
        # pooling after the LIF instead computes a different network, and nothing downstream
        # would have complained.
        F = torch.nn.functional
        pool = net.max_pooling
        h1, z1 = self.cvs1(x_frame, z1, phase="read", no_write=no_write)
        s1, self._m1 = net.lif1(F.max_pool2d(self._apply_cal(h1, 0), pool), self._m1)
        h2, z2 = self.cvs2(s1, z2, phase="read", no_write=no_write)
        s2, self._m2 = net.lif2(F.max_pool2d(self._apply_cal(h2, 1), pool), self._m2)
        s2 = s2.flatten(1)
        out, z3 = self.vs(s2, z3, phase="read" if no_write else "write",
                          gate_bias_row=self.args.gate,
                          drive=(torch.zeros(z3.shape[0], z3.shape[1],
                                             device=z3.device, dtype=z3.dtype)
                                 if no_write else None))
        return self._apply_cal(out, 2), [z1, z2, z3]

    def state_after_write(self, xs):
        """Stream the sample. Every frame is a full forward, because each layer feeds the next."""
        B = xs.shape[1]
        zs = self.init_states(B)
        self._m1 = self.net.lif1.init_leaky()
        self._m2 = self.net.lif2.init_leaky()
        for t in range(xs.shape[0]):
            _, zs = self._propagate(xs[t], zs, no_write=False)
            self.write_forwards += 1
        return zs

    def reads(self, zs, steps=None):
        """``R`` non-writing reads. Neuronal membranes are re-initialised, as on the dense path."""
        R = steps or self.R
        self._m1 = self.net.lif1.init_leaky()
        self._m2 = self.net.lif2.init_leaky()
        probe = torch.full_like(self._probe_like, self.v_probe) if False else None
        outs = []
        for _ in range(R):
            out, zs = self._propagate(self._probe_for(zs[0].shape[0]), zs, no_write=True)
            outs.append(out)
        return outs, zs


class AllVolatileMSNN(LayerCalibrationMixin, PM.OutputVolatileCell):
    """Fc1 and fc2 both volatile; two explicit states threaded through the dense network.

    The cost inverts relative to the reported cohort. There, MSNN was the cheap architecture
    because its single volatile layer is ``fc2`` at 64->10. Making ``fc1`` volatile too puts a
    579x128 Poole-Frenkel map in the read path -- the largest layer in either network -- so
    all-layer MSNN is expected to cost more than all-layer MCSNN, whose conv layers reduce to
    small pre-computed matrices. Measured, not assumed: see :func:`epoch_cost`.

    No change is made to ``VolatileSynapse``. The non-writing read is obtained by passing a zero
    drive sized from the state, which is what the reported cell already does. Adding a flag to
    the dense synapse would mean editing the module every reported number depends on, for a
    feasibility-only cohort.
    """

    LAYERS = ("fc1", "fc2")

    def __init__(self, arm, n_in, ncls, a, seed, **kw):
        super().__init__(arm, n_in, ncls, a, seed, **kw)
        if self.kind != "dense":
            raise AssertionError(f"AllVolatileMSNN needs the dense path, got kind={self.kind!r}")
        net = self.net
        prof = self.vs.profile
        # vs2 IS the inherited output synapse on fc2; only fc1 needs wrapping.
        self.vs1 = VolatileSynapse(net.fc1, prof, k=self.vs.k, dt=self.vs.trace.dt,
                                      rho=self.vs.rho, polarity=self.vs.polarity,
                                      span_decades=tuple(self.args.span),
                                      tmax_tau=getattr(self.vs.trace, "tmax_tau", 21.0))
        self.synapses = (self.vs1, self.vs)
        self.write_forwards = 0

    # -- state -------------------------------------------------------------
    def init_states(self, B):
        return [s.init_state(B) for s in self.synapses]

    def hold_all(self, zs, seconds):
        return [s.hold(z, seconds) for s, z in zip(self.synapses, zs)]

    def snapshot(self, zs):
        return [z.detach().clone() for z in zs]

    def restore(self, snap):
        return [z.clone() for z in snap]

    def clear(self, zs, which=None):
        names = set(self.LAYERS if which is None else which)
        return [torch.zeros_like(z) if n in names else z for n, z in zip(self.LAYERS, zs)]

    def preserve_only(self, zs, name):
        return self.clear(zs, which=[n for n in self.LAYERS if n != name])

    # -- forward -----------------------------------------------------------
    def _dense_read(self, syn, x, z, *, no_write):
        """A dense volatile read using a pre-computed (rows, n_out) matrix.

        Same algebra as the conv case: ``q`` is row-indexed, so it factors out of the pos/neg
        subtraction as a per-row scalar and the Poole-Frenkel map can be evaluated once at the
        single drive voltage instead of once per (sample, synapse) element. On ``fc1`` that is a
        (B, 579, 128) map replaced by a (579, 128) one -- 64x fewer evaluations at B=64, which
        is what makes all-layer MSNN affordable at all.

        Falls through to the shipped synapse whenever the input is not single-valued, so this is
        an accelerator for the case the network is actually in, never a substitute for the model.
        """
        v, one_valued = single_nonzero_value(x)
        if not one_valued or (v is not None and x.requires_grad and not bool(v == 1)):
            return syn(x, z, phase="read" if no_write else "write",
                       gate_bias_row=self.args.gate,
                       drive=self._zero_drive(z) if no_write else None)
        ones = torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)
        bias_col = torch.zeros_like(ones) if self.args.gate else ones
        xin = torch.cat([x, bias_col], dim=1)                       # (B, rows)
        u = self._zero_drive(z) if no_write else xin
        dec = torch.as_tensor(syn.trace.decays, device=z.device, dtype=z.dtype)
        z = z * dec + u.unsqueeze(-1).to(z.dtype)
        q = syn.read_trace(z)
        term = q if syn.polarity == "decay" else (1.0 - q)
        factor = 1.0 + syn.gain * term                              # (B, rows)

        G, k_I, c, d_epsilon = syn.base._grid_and_params(x.device)
        rows = z.shape[1]
        cols = G.shape[1]
        vv = 1.0 if v is None else float(v)
        Vone = torch.full((rows, cols), syn.base.k_V * vv, device=x.device, dtype=x.dtype)
        if c is None:
            I_on = Vone * G
        else:
            from mnn_torch.devices import compute_PooleFrenkel_current_torch
            I_on = compute_PooleFrenkel_current_torch(Vone, c, d_epsilon)
        # c is (1, rows, cols), so the PF call returns a leading singleton dim; slicing before
        # collapsing it slices the row axis instead of the pos/neg column pairs.
        I_on = I_on.reshape(rows, cols)
        W_eff = (I_on[:, 0::2] - I_on[:, 1::2]) / k_I                # (rows, n_out)
        drive_x = xin if (v is None or bool(v == 1)) else (xin != 0).to(xin.dtype)
        out = (drive_x * factor.to(drive_x.dtype)) @ W_eff.to(drive_x.dtype)
        return out, z

    @staticmethod
    def _zero_drive(z):
        """Sized from the state, never from the input: that mismatch is a shipped bug here."""
        return torch.zeros(z.shape[0], z.shape[1], device=z.device, dtype=z.dtype)

    def _propagate(self, x_frame, zs, *, no_write):
        """Fc1 -> lif1 -> fc2, matching TemporalMSNN.forward (no pooling on this path)."""
        net = self.net
        z1, z2 = zs
        h1, z1 = self._dense_read(self.vs1, x_frame, z1, no_write=no_write)
        s1, self._m1 = net.lif1(self._apply_cal(h1, 0), self._m1)
        out, z2 = self._dense_read(self.vs, s1, z2, no_write=no_write)
        return self._apply_cal(out, 1), [z1, z2]

    def state_after_write(self, xs):
        B = xs.shape[1]
        zs = self.init_states(B)
        self._m1 = self.net.lif1.init_leaky()
        for t in range(xs.shape[0]):
            _, zs = self._propagate(xs[t], zs, no_write=False)
            self.write_forwards += 1
        return zs

    def reads(self, zs, steps=None):
        R = steps or self.R
        self._m1 = self.net.lif1.init_leaky()
        outs = []
        for _ in range(R):
            out, zs = self._propagate(self._probe_for(zs[0].shape[0]), zs, no_write=True)
            outs.append(out)
        return outs, zs




# ===========================================================================
# The final spiking readout
# ===========================================================================
class SpikingReadoutMixin:
    """Integer spike counts over the probe ticks, ties resolved on the final membrane.

    Why this replaces mean-then-argmax. The development runs averaged the twelve raw read
    currents and took an argmax. That is neither this readout nor a spiking one,
    so its accuracies are not comparable to anything and -- more importantly -- calibration fitted
    against it targets the wrong signal. The output LIF is what turns current into a decision, so
    the firing fraction that calibration places has to be measured on this path.

    The tie rule is the reported primary. Maximise the spike count, then among the tied classes
    only take the largest final output-membrane potential. A class losing on count can never win
    on membrane. Deterministic and label-free; no claim is made that the membrane recovers
    sub-threshold information.
    """

    def _out_lif(self):
        """The output LIF.

        Not named ``out_lif``: ``OutputVolatileCell.__init__`` already binds that as an
        attribute holding the module, so a method of the same name is shadowed and calling it
        invokes the LIF with no input. The parent's attribute is preferred when present.
        """
        got = getattr(self, "out_lif", None)
        if isinstance(got, torch.nn.Module):
            return got
        return self.net.lif3 if hasattr(self.net, "lif3") and self.kind != "dense" \
            else self.net.lif2

    def spike_counts(self, outs):
        """``(counts, final_membrane)`` from the calibrated read currents."""
        lif = self._out_lif()
        mem = lif.init_leaky()
        counts = None
        for cur in outs:
            s, mem = lif(cur, mem)
            counts = s if counts is None else counts + s
        return counts, mem

    def classify(self, outs):
        """Predicted class under the primary membrane tie rule."""
        cnt, mem = self.spike_counts(outs)
        best = cnt.max(dim=1, keepdim=True).values
        tied = cnt >= best                       # ">=" so exact ties are all admitted
        masked = mem.masked_fill(~tied, float("-inf"))
        return masked.argmax(dim=1), cnt, mem

    def set_probe_frame(self, like):
        """Record the per-sample probe shape, not a batch-sized tensor.

        Defined once, on the mixin, so both cells share one definition and a batch-size fix
        cannot reach only one of them: a probe pinned to the batch its cell was created with
        fails on any other. Storing the tensor is the error this avoids. The probe is uniform
        and label-independent, so only its per-sample
        shape and amplitude carry information.
        """
        self._probe_shape = tuple(like.shape[1:])
        self._probe_dtype = like.dtype
        return self._probe_for(like.shape[0])

    def _probe_for(self, batch):
        p = torch.full((int(batch),) + self._probe_shape, self.v_probe,
                       dtype=self._probe_dtype)
        assert p.unique().numel() == 1, "probe frame must be uniform"
        return p

    def output_firing_fraction(self, outs):
        """Fraction of output units spiking per tick -- the diagnostic calibration targets."""
        lif = self._out_lif()
        mem = lif.init_leaky()
        tot = n = 0.0
        for cur in outs:
            s, mem = lif(cur, mem)
            tot += float(s.mean()); n += 1
        return tot / max(n, 1)


for _c in (AllVolatileMCSNN, AllVolatileMSNN):
    _c.__bases__ = (SpikingReadoutMixin,) + _c.__bases__


# ===========================================================================
# The calibration controller
# ===========================================================================
def _layer_firing_mcsnn(self, xs, idx):
    """Firing fraction of the LIF immediately downstream of volatile layer ``idx``.

    Measured on the probe path with the non-writing read, because that is the path the delayed
    decision is read through and therefore the one calibration must place.
    """
    import torch.nn.functional as F
    net = self.net
    zs = self.hold_all(self.state_after_write(xs), PM.MEMORY_DELAY_S)
    self._m1 = net.lif1.init_leaky(); self._m2 = net.lif2.init_leaky()
    m_out = self._out_lif().init_leaky()
    pool = net.max_pooling
    tot = n = 0.0
    with torch.no_grad():
        for _ in range(self.R):
            z1, z2, z3 = zs
            h1, z1 = self.cvs1(self._probe_for(z1.shape[0]), z1, phase="read", no_write=True)
            s1, self._m1 = net.lif1(F.max_pool2d(self._apply_cal(h1, 0), pool), self._m1)
            if idx == 0: tot += float(s1.mean()); n += 1
            h2, z2 = self.cvs2(s1, z2, phase="read", no_write=True)
            s2, self._m2 = net.lif2(F.max_pool2d(self._apply_cal(h2, 1), pool), self._m2)
            if idx == 1: tot += float(s2.mean()); n += 1
            o, z3 = self.vs(s2.flatten(1), z3, phase="read", gate_bias_row=self.args.gate,
                            drive=torch.zeros(z3.shape[0], z3.shape[1]))
            so, m_out = self._out_lif()(self._apply_cal(o, 2), m_out)
            if idx == 2: tot += float(so.mean()); n += 1
            zs = [z1, z2, z3]
    return tot / max(n, 1)


def _layer_firing_msnn(self, xs, idx):
    net = self.net
    zs = self.hold_all(self.state_after_write(xs), PM.MEMORY_DELAY_S)
    self._m1 = net.lif1.init_leaky()
    m_out = self._out_lif().init_leaky()
    tot = n = 0.0
    with torch.no_grad():
        for _ in range(self.R):
            z1, z2 = zs
            h1, z1 = self._dense_read(self.vs1, self._probe_for(z1.shape[0]), z1, no_write=True)
            s1, self._m1 = net.lif1(self._apply_cal(h1, 0), self._m1)
            if idx == 0: tot += float(s1.mean()); n += 1
            o, z2 = self._dense_read(self.vs, s1, z2, no_write=True)
            so, m_out = self._out_lif()(self._apply_cal(o, 1), m_out)
            if idx == 1: tot += float(so.mean()); n += 1
            zs = [z1, z2]
    return tot / max(n, 1)


AllVolatileMCSNN._layer_firing = _layer_firing_mcsnn
AllVolatileMSNN._layer_firing = _layer_firing_msnn


def calibrate_iterative(self, xs, target=0.15, tol=0.02, max_iter=12, span=8.0, verbose=False):
    """Sequential calibration with the offset found by bisection on measured firing.

    Why iteration is necessary, not defensive. The single static placement used during development
    sets the offset from a quantile of the standardised pre-LIF signal, which would be right for a
    memoryless threshold. The output LIF integrates across twelve probe ticks, so firing is a
    dynamic quantity and the static quantile does not predict it: measured 0.328 and 0.188 against
    a 0.15 target. The offset therefore has to be found by measuring the firing it actually
    produces.

    Why bisection. It is deterministic given fixed inputs, needs no step size, and converges
    monotonically because firing is monotone in the offset -- raising the offset can only add
    spikes. A gradient or secant step would be faster and would depend on the local slope, which
    is exactly the quantity the static placement got wrong.

    Layers are calibrated in order and frozen before the next is measured, so each is placed
    against the upstream it will actually see. Label-free throughout: only firing fractions and
    training-split inputs are used.

    Returns one record per layer with the achieved firing, the iterations used, and whether it
    landed inside tolerance. A layer outside tolerance is not retried and its target is not
    relaxed -- the caller fails that seed.
    """
    n = len(self.synapses)
    self.cal = [None] * n
    records = []
    for i in range(n):
        ma, sa = self._probe_prelif(xs, i)
        st = torch.ones_like(sa)

        def set_offset(b):
            self.cal[i] = (ma, sa, st, torch.full_like(ma, float(b)))
            return self._layer_firing(xs, i)

        lo, hi = -span, span
        f_lo, f_hi = set_offset(lo), set_offset(hi)
        used, f, b = 0, None, 0.0
        if not (f_lo <= target <= f_hi):
            # Target unreachable within the bracket: take the closer end and report it
            b = lo if abs(f_lo - target) < abs(f_hi - target) else hi
            f = set_offset(b)
        else:
            for used in range(1, max_iter + 1):
                b = 0.5 * (lo + hi)
                f = set_offset(b)
                if abs(f - target) <= tol:
                    break
                if f > target:
                    hi = b
                else:
                    lo = b
        set_offset(b)                                   # Freeze the accepted offset
        ok = abs(f - target) <= tol
        records.append({"layer": self.LAYERS[i], "offset": float(b), "firing": float(f),
                        "iterations": int(used), "in_tolerance": bool(ok),
                        "bracket_firing": [float(f_lo), float(f_hi)]})
        if verbose:
            print(f"    {self.LAYERS[i]:6} f={f:.4f} b={b:+.3f} iters={used} ok={ok}", flush=True)
    return records


AllVolatileMCSNN.calibrate_iterative = calibrate_iterative
AllVolatileMSNN.calibrate_iterative = calibrate_iterative


# ===========================================================================
# Pre-lif sampling (restored: an over-greedy edit removed these)
# ===========================================================================
def _collect_prelif_mcsnn(self, xs):
    """Pre-LIF statistics of every volatile layer over the write phase."""
    import torch.nn.functional as F
    net, B = self.net, xs.shape[1]
    zs = self.init_states(B)
    self._m1 = net.lif1.init_leaky(); self._m2 = net.lif2.init_leaky()
    pool = net.max_pooling
    acc = [[], [], []]
    with torch.no_grad():
        for t in range(xs.shape[0]):
            z1, z2, z3 = zs
            h1, z1 = self.cvs1(xs[t], z1, phase="write")
            acc[0].append(h1)
            s1, self._m1 = net.lif1(F.max_pool2d(self._apply_cal(h1, 0), pool), self._m1)
            h2, z2 = self.cvs2(s1, z2, phase="write")
            acc[1].append(h2)
            s2, self._m2 = net.lif2(F.max_pool2d(self._apply_cal(h2, 1), pool), self._m2)
            o, z3 = self.vs(s2.flatten(1), z3, phase="write", gate_bias_row=self.args.gate)
            acc[2].append(o)
            zs = [z1, z2, z3]
    return [_stats(torch.cat(a, 0)) for a in acc]


def _collect_prelif_msnn(self, xs):
    net, B = self.net, xs.shape[1]
    zs = self.init_states(B)
    self._m1 = net.lif1.init_leaky()
    acc = [[], []]
    with torch.no_grad():
        for t in range(xs.shape[0]):
            z1, z2 = zs
            h1, z1 = self._dense_read(self.vs1, xs[t], z1, no_write=False)
            acc[0].append(h1)
            s1, self._m1 = net.lif1(self._apply_cal(h1, 0), self._m1)
            o, z2 = self._dense_read(self.vs, s1, z2, no_write=False)
            acc[1].append(o)
            zs = [z1, z2]
    return [_stats(torch.cat(a, 0)) for a in acc]


def _probe_prelif_mcsnn(self, xs, idx):
    """Layer ``idx``'s pre-LIF output over the non-writing probe ticks, upstream calibration on."""
    import torch.nn.functional as F
    net = self.net
    zs = self.hold_all(self.state_after_write(xs), PM.MEMORY_DELAY_S)
    self._m1 = net.lif1.init_leaky(); self._m2 = net.lif2.init_leaky()
    pool = net.max_pooling
    acc = []
    with torch.no_grad():
        for _ in range(self.R):
            z1, z2, z3 = zs
            h1, z1 = self.cvs1(self._probe_for(z1.shape[0]), z1, phase="read", no_write=True)
            c1 = F.max_pool2d(self._apply_cal(h1, 0), pool)
            if idx == 0: acc.append(c1)
            s1, self._m1 = net.lif1(c1, self._m1)
            h2, z2 = self.cvs2(s1, z2, phase="read", no_write=True)
            c2 = F.max_pool2d(self._apply_cal(h2, 1), pool)
            if idx == 1: acc.append(c2)
            s2, self._m2 = net.lif2(c2, self._m2)
            o, z3 = self.vs(s2.flatten(1), z3, phase="read", gate_bias_row=self.args.gate,
                            drive=torch.zeros(z3.shape[0], z3.shape[1]))
            if idx == 2: acc.append(self._apply_cal(o, 2))
            zs = [z1, z2, z3]
    t = torch.cat(acc, 0)
    if getattr(self, "_raw_capture", None) is not None:
        self._raw_capture.append(t)
    return _stats(t)


def _probe_prelif_msnn(self, xs, idx):
    net = self.net
    zs = self.hold_all(self.state_after_write(xs), PM.MEMORY_DELAY_S)
    self._m1 = net.lif1.init_leaky()
    acc = []
    with torch.no_grad():
        for _ in range(self.R):
            z1, z2 = zs
            h1, z1 = self._dense_read(self.vs1, self._probe_for(z1.shape[0]), z1, no_write=True)
            if idx == 0: acc.append(self._apply_cal(h1, 0))
            s1, self._m1 = net.lif1(self._apply_cal(h1, 0), self._m1)
            o, z2 = self._dense_read(self.vs, s1, z2, no_write=True)
            if idx == 1: acc.append(self._apply_cal(o, 1))
            zs = [z1, z2]
    t = torch.cat(acc, 0)
    if getattr(self, "_raw_capture", None) is not None:
        self._raw_capture.append(t)
    return _stats(t)


def _probe_prelif_raw_generic(self, xs, idx):
    keep, self._raw_capture = getattr(self, "_raw_capture", None), []
    self._probe_prelif(xs, idx)
    out = torch.cat(self._raw_capture, 0) if self._raw_capture else torch.zeros(1, 1)
    self._raw_capture = keep
    return out


AllVolatileMCSNN._collect_prelif = _collect_prelif_mcsnn
AllVolatileMSNN._collect_prelif = _collect_prelif_msnn
AllVolatileMCSNN._probe_prelif = _probe_prelif_mcsnn
AllVolatileMSNN._probe_prelif = _probe_prelif_msnn
AllVolatileMCSNN._probe_prelif_raw = _probe_prelif_raw_generic
AllVolatileMSNN._probe_prelif_raw = _probe_prelif_raw_generic
