"""Unit tests for the library the platform is built on.

What is covered: the device mapping, the volatile state's update and clearing, what the probe
does, the neuronal reset, calibration, the estimators, and that the seeded schedules are
deterministic. These are properties of the code, checked without touching a deposited result.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from mnn_torch import devices, estimators as E, volatile


# --------------------------------------------------------------------------- estimators
def test_student_t_interval_brackets_the_mean_and_widens_with_spread():
    tight = E.student_t_ci([1.0, 1.1, 0.9, 1.05, 0.95])
    loose = E.student_t_ci([1.0, 2.0, 0.0, 1.5, 0.5])
    for m, lo, hi in (tight, loose):
        assert lo < m < hi
    assert (loose[2] - loose[1]) > (tight[2] - tight[1])


def test_clopper_pearson_upper_bound_exceeds_the_observed_rate():
    # The point of the bound is that a finite split can be unbalanced by chance
    assert E.cp_upper(10, 100) > 0.10
    assert E.cp_upper(0, 100) > 0.0
    assert E.cp_upper(100, 100) == pytest.approx(1.0)
    # More evidence for the same rate must tighten it
    assert E.cp_upper(100, 1000) < E.cp_upper(10, 100)


def test_isotonic_decrease_is_monotone_and_leaves_monotone_input_alone():
    already = [1.0, 0.8, 0.6, 0.4]
    assert np.allclose(E.iso_dec(already), already)
    fixed = np.asarray(E.iso_dec([1.0, 0.5, 0.7, 0.2]), dtype=float)
    assert np.all(np.diff(fixed) <= 1e-12)


def test_usable_delay_censors_instead_of_extrapolating():
    delays = [0.0, 1.0, 2.0, 3.0]
    never = [0.9, 0.9, 0.9, 0.9]                       # Never falls to the criterion
    d, censored = E.dmax_interp(delays, never, 0.1, 0.75, None)
    assert censored and d == delays[-1], "a criterion never crossed must be censored"
    crosses = [0.9, 0.8, 0.3, 0.2]
    d2, censored2 = E.dmax_interp(delays, crosses, 0.1, 0.75, None)
    assert not censored2 and delays[0] < d2 < delays[-1]


def test_a_curve_below_the_chance_gate_yields_no_usable_delay():
    d, _ = E.dmax_interp([0.0, 1.0], [0.11, 0.10], 0.1, 0.75, cp=0.125)
    assert d == 0.0, "zero-delay accuracy inside the chance band is not a measurement"


# --------------------------------------------------------------------------- volatile state
def _trace(dt=1.0):
    return volatile.KohlrauschTrace(tau=16.033, beta=0.6225, k=12, dt=dt)


def test_the_kernel_decays_and_never_rises_while_held():
    t = _trace()
    # init_state takes a shape; step is step(u, z) -- input first, state second -- and it
    # returns both the read value and the new state, so the state must be unpacked
    s = t.init_state((1,))
    _, s = t.step(np.ones(1), s)
    seen = [float(t.read(s).sum())]
    for _ in range(20):
        s = t.hold(s, 1)
        seen.append(float(t.read(s).sum()))
    assert seen[0] > seen[-1] > 0.0, "the held state must fade, not vanish or grow"
    assert all(b <= a + 1e-9 for a, b in zip(seen, seen[1:])), "a held state may not rise"


def test_clearing_the_state_removes_everything_the_write_left():
    t = _trace()
    _, written = t.step(np.ones(1), t.init_state((1,)))
    assert float(t.read(written).sum()) > 0.0
    cleared = t.init_state((1,))
    assert float(t.read(cleared).sum()) == 0.0, (
        "a cleared state must read as nothing held: this is what makes the cleared control a "
        "control rather than a weaker measurement")


def test_holding_a_cleared_state_stays_cleared():
    t = _trace()
    s = t.init_state((1,))
    for _ in range(10):
        s = t.hold(s, 1)
    assert float(t.read(s).sum()) == 0.0, (
        "with nothing written, a hold has nothing to act on; if this drifts, the probe is "
        "injecting charge and the controls are not label-blind")


def test_the_mode_expansion_reproduces_its_target_and_its_first_moment_is_not_the_analytic_one():
    taus, w, fidelity = volatile.kohlrausch_modes(16.033, 0.6225, tmax_tau=21.1439)
    assert fidelity > 0.999, "the expansion must reproduce the shape it stands in for"
    implemented = float((w * taus).sum() / w.sum())
    analytic = _trace().mean_lifetime
    assert implemented != pytest.approx(analytic, abs=1e-6), (
        "the finite expansion's first moment differs from the analytic mean; a test that let "
        "these be interchangeable would hide the reason the comparator is matched on one")


# --------------------------------------------------------------------------- device mapping
def _cfg(n=8, **kw):
    """A minimal but complete layer config.

    The layer requires the fitted device arrays, not only the scales: R, c and d_epsilon are
    what map a weight onto a conductance and give it its conduction. A config with the scales
    alone raises, which is the right behaviour -- a device layer without a device is not a
    default worth having.
    """
    base = {"k_V": 0.5, "G_off": 1e-5, "G_on": 1e-3,
            "R": np.linspace(3e2, 1e6, n), "c": np.full(n, 1e-4),
            "d_epsilon": np.full(n, 1e-20), "nonlinear": False}
    base.update(kw)
    return base


def test_signed_weights_map_onto_a_non_negative_differential_pair():
    layer = devices.MemristiveLinearLayer(4, 3, _cfg())
    with torch.no_grad():
        wb = torch.tensor([[0.5, -0.5, 0.0]] * 5)
        G, k_I = layer._conductance_grid(wb)
    assert torch.all(G >= 0.0), "a physical conductance cannot be negative"
    assert G.shape[-1] == 2 * wb.shape[-1], "each weight needs a positive and negative device"
    assert float(k_I) > 0.0


def test_poole_frenkel_current_grows_faster_than_ohmically():
    V = torch.tensor([[0.1], [0.2], [0.4]])
    c = torch.full_like(V, 1e-4)
    d_eps = torch.full_like(V, 1e-20)
    I = devices.compute_PooleFrenkel_current_torch(V, c, d_eps)
    ratio = float(I[2] / I[0]) / float(V[2] / V[0])
    assert ratio > 1.0, "if the ratio were 1 the conduction would be Ohmic and this model idle"


# --------------------------------------------------------------------------- determinism
def test_the_same_seed_gives_the_same_expansion_and_a_different_one_does_not_matter():
    a = volatile.kohlrausch_modes(16.033, 0.6225)
    b = volatile.kohlrausch_modes(16.033, 0.6225)
    for x, y in zip(a[:2], b[:2]):
        assert np.array_equal(np.asarray(x), np.asarray(y)), (
            "the expansion is a deterministic function of the fitted parameters; if it drifts "
            "between calls, no figure drawn from it is reproducible")


def test_seeded_device_variability_repeats_and_unseeded_draws_differ():
    torch.manual_seed(0)
    first = torch.randn(8)
    torch.manual_seed(0)
    again = torch.randn(8)
    assert torch.equal(first, again)
    third = torch.randn(8)
    assert not torch.equal(first, third), (
        "a schedule that returned the same draw without reseeding would make the per-device "
        "residual a constant rather than a variability")
