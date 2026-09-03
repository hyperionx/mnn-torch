"""The retention figures render, and they agree with the arrays they are drawn from.

A figure that silently disagrees with the measurement is worse than one that fails: it looks like
evidence. So the plotting functions assert against the archives internally, and these tests check
both that they render and that those assertions would fire on drift.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure

import quantities
from plotting import retention as PR


def _registered_producers():
    """Every retention figure the registry names, as callables."""
    from plotting.common import FIGURES
    return [getattr(PR, fn) for (mod, fn) in FIGURES if mod == "retention"]


# ---------------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fn", _registered_producers(), ids=lambda f: f.__name__)
def test_every_registered_retention_figure_renders(fn):
    fig = fn()
    try:
        assert isinstance(fig, Figure)
        assert fig.get_axes(), f"{fn.__name__} returned a figure with no axes"
    finally:
        matplotlib.pyplot.close(fig)


def test_plotting_functions_take_no_data_arguments():
    """A notebook cell must be able to call these with no data plumbing."""
    import inspect
    for fn in _registered_producers():
        for p in inspect.signature(fn).parameters.values():
            assert p.default is not inspect._empty, (fn.__name__, p.name)


# ---------------------------------------------------------------------------
# The numbers the figures mark
# ---------------------------------------------------------------------------
def test_the_two_crossovers_are_named_for_their_comparators_and_differ():
    """A crossover is only defined against a named comparator, so both must be distinct."""
    ident = PR._kernel_identities()
    for k in ("implemented_mean", "analytic_mean",
              "crossover_vs_implemented_mean_s", "crossover_vs_analytic_mean_s"):
        assert k in ident, k
    # The finite mode expansion's first moment is longer than the analytic mean lifetime
    # (23.428 s against 23.032 s), and the shorter comparator is crossed first -- so the two
    # crossings are ordered the opposite way round from the two means.
    assert ident["analytic_mean"] < ident["implemented_mean"]
    assert ident["crossover_vs_analytic_mean_s"] < ident["crossover_vs_implemented_mean_s"]


def test_the_drawn_kernel_is_the_one_the_numbers_describe(monkeypatch):
    """The internal tie between the panel's own modes and the computed mean must be real."""
    real = quantities.values()
    drifted = dict(real, **{"kernel.implemented_mean": real["kernel.implemented_mean"] * 2.0})
    monkeypatch.setattr(quantities, "values", lambda: drifted)
    with pytest.raises(AssertionError, match="first moment"):
        PR.device_to_primitive()


def test_a_missing_quantity_is_a_raise_not_a_silent_gap(monkeypatch):
    without = {k: v for k, v in quantities.values().items()
               if k != "kernel.crossover_vs_analytic_mean_s"}
    monkeypatch.setattr(quantities, "values", lambda: without)
    with pytest.raises(KeyError, match="crossover_vs_analytic_mean_s"):
        PR._kernel_identities()


# ---------------------------------------------------------------------------
# The kernel itself, as ordinary assertions on the measurement
# ---------------------------------------------------------------------------
def test_the_measured_kernel_is_stretched_and_seconds_scale():
    q = quantities.values()
    assert 0.0 < q["kernel.beta"] < 1.0, "a stretched exponential has beta below one"
    assert 10.0 < q["kernel.tau"] < 25.0, "the measured scale is seconds, not milliseconds"
    # a stretched exponential's mean lifetime exceeds its scale parameter
    assert q["kernel.analytic_mean"] > q["kernel.tau"]


def test_the_mode_expansion_covers_the_decades_it_claims():
    q = quantities.values()
    assert q["kernel.n_modes_nonzero"] >= 8
    assert q["kernel.mode_tau_min"] < q["kernel.tau"] < q["kernel.mode_tau_max"]
    assert q["kernel.fidelity"] > 0.99, "the expansion must reproduce its own target"


def test_the_implemented_mean_is_the_weighted_first_moment_of_the_modes():
    """Recompute it from the modes, independently of the module that reports it."""
    from mnn_torch.volatile import ITO_REFERENCE, kohlrausch_modes
    taus, w, _ = kohlrausch_modes(ITO_REFERENCE["tau_kww"], ITO_REFERENCE["beta"],
                                  tmax_tau=quantities.KERNEL_TMAX_TAU)
    assert float((w * taus).sum() / w.sum()) == pytest.approx(
        quantities.values()["kernel.implemented_mean"], rel=1e-12)


def test_the_relaxation_traces_are_monotone_decays_over_the_measured_window():
    """The nine claim-bearing traces, straight out of the archive."""
    from mnn_torch import archives as paths
    with np.load(paths.archive("device"), allow_pickle=False) as z:
        off, t, i = z["ito_trace_offsets"], z["ito_trace_t_flat"], z["ito_trace_i_flat"]
        n = int(z["ito_trace_run"].shape[0])
    assert n == 9
    for k in range(n):
        tt, ii = t[off[k]:off[k + 1]], i[off[k]:off[k + 1]]
        assert tt.size > 12 and np.all(np.diff(tt) > 0), f"trace {k}: time is not increasing"
        # a decay: the last decile sits below the first, with no requirement of monotonicity
        # pointwise, because the measurement carries noise
        assert ii[-max(1, ii.size // 10):].mean() < ii[:max(1, ii.size // 10)].mean()
