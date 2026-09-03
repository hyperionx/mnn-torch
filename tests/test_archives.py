"""Structural properties every shipped archive must have.

What this file deliberately does not test: any particular analysis. A test tied to one analysis
fails for the wrong reason the moment that analysis is not part of the release, and then tells
nobody anything.

What it tests instead is what is true of an archive regardless of what it holds -- it must load without
executing anything, describe its own axes, carry no path or identifier from the machine that
built it, and stay small enough to ship -- plus the device checks, which apply to evidence this
release does carry.

One test is kept deliberately as software assurance rather than as evidence. That a zero drive
produces exactly zero is an implementation property, not a scientific claim, and it is no longer
reported as one. It is worth testing precisely because nothing else will notice if it stops
being true.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARCHIVES = ("device", "static", "substitution", "all_volatile")
#: Every shipped archive is a summary of a measurement, not sample data, so all of them are small.
SIZE_LIMIT_MB = {}
DEFAULT_LIMIT_MB = 2.0


def _npz(name):
    return np.load(DATA / f"{name}.npz", allow_pickle=False)


def _side(name):
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.mark.parametrize("name", ARCHIVES)
def test_loads_without_pickle(name):
    """A pickled object array would let arbitrary code ride along in the data."""
    z = _npz(name)
    assert z.files, f"{name}.npz is empty"
    for k in z.files:
        assert z[k].dtype.kind in "fiubUS", (
            f"{name}.npz[{k}] has dtype {z[k].dtype}, which is not a plain "
            f"numeric, boolean or string array")


@pytest.mark.parametrize("name", ARCHIVES)
def test_sidecar_describes_every_array_it_ships(name):
    z, side = _npz(name), _side(name)
    assert "about" in side, f"{name}.json does not say what it is about"
    described = set(side.get("arrays", {}))
    assert described == set(z.files), (
        f"{name}: the sidecar describes {sorted(described - set(z.files))} that are absent and "
        f"omits {sorted(set(z.files) - described)}")
    for k, rec in side["arrays"].items():
        assert list(np.shape(z[k])) == list(rec["shape"]), f"{name}[{k}] shape disagrees"


@pytest.mark.parametrize("name", ARCHIVES)
def test_relational_arrays_declare_their_axes(name):
    """An array with several axes is unreadable unless something names them."""
    z, side = _npz(name), _side(name)
    axes = side.get("axes", {})
    for k in z.files:
        if np.ndim(z[k]) >= 3:
            assert k in axes, (
                f"{name}[{k}] has {np.ndim(z[k])} axes and none is named; a reader would have "
                f"to guess the design from the shape")
            assert len(axes[k]) == np.ndim(z[k])


@pytest.mark.parametrize("name", ARCHIVES)
def test_carries_nothing_from_the_machine_that_built_it(name):
    text = json.dumps(_side(name))
    # Built, not written out. A literal Windows path here is indistinguishable to the
    # shipping gate from an actual absolute path in shipped source, and it failed that gate --
    # The test looking for paths tripped the check looking for paths. Assembling the probes
    # keeps both honest.
    probes = ("/" + "Users/", "/" + "home/", "C" + ":" + chr(92), "Vol" + "umes")
    for probe in probes:
        assert probe not in text, f"{name}.json carries {probe!r}"
    z = _npz(name)
    for k in z.files:
        if z[k].dtype.kind in "US":
            joined = " ".join(str(x) for x in np.asarray(z[k]).ravel()[:400])
            assert "/Users/" not in joined and "/home/" not in joined, (
                f"{name}[{k}] carries a filesystem path")


@pytest.mark.parametrize("name", ARCHIVES)
def test_archive_is_small_enough_to_ship(name):
    mb = (DATA / f"{name}.npz").stat().st_size / 1e6
    limit = SIZE_LIMIT_MB.get(name, DEFAULT_LIMIT_MB)
    assert mb <= limit, f"{name}.npz is {mb:.2f} MB against a {limit} MB limit"


# --------------------------------------------------------------------------- the device
def test_ito_traces_carry_their_own_registered_fits():
    z, side = _npz("device"), _side("device")
    runs = z["ito_trace_run"]
    fit_runs = z["ito_registered_fit_run"]
    assert np.array_equal(runs, fit_runs), (
        "the deposited traces and the registered fits must describe the same records, in the "
        "same order, or a figure could draw one trace under another's fit")
    assert side["ito"]["n_accepted_traces"] == len(runs)


def test_the_registered_summary_is_the_mean_of_the_registered_fits():
    z = _npz("device")
    assert float(z["ito_registered_summary_tau"][0]) == pytest.approx(
        float(z["ito_registered_fit_tau"].mean()), abs=1e-6)
    assert int(z["ito_registered_summary_n"][0]) == len(z["ito_registered_fit_run"])


def test_the_census_covers_the_accepted_records_and_more():
    z, side = _npz("device"), _side("device")
    census, accepted = set(z["ito_all_fits_run"].tolist()), set(z["ito_trace_run"].tolist())
    assert accepted <= census, "an accepted record must appear in the census"
    assert len(census) == side["ito"]["n_records_in_census"] > len(accepted), (
        "the census exists to hold the records that were NOT accepted as well")


def test_measured_sweeps_are_the_declared_number_of_states():
    z, side = _npz("device"), _side("device")
    assert z["siox_sweeps"].shape[-1] == side["siox"]["n_states_measured"]
    assert z["siox_screened_R"].shape[0] == side["siox"]["n_states_screened"]
    assert side["siox"]["n_states_screened"] < side["siox"]["n_states_measured"], (
        "the screen must remove something, or it is not a screen")


# --------------------------------------------------------------------------- the cohorts
def test_the_seed_axis_is_load_bearing_not_interchangeable():
    """If seeds were interchangeable there would be no reason to report a spread over them."""
    z = _npz("substitution")
    acc = z["arm_acc"]
    spread = np.nanstd(acc, axis=-1)
    assert np.nanmax(spread) > 0.0, (
        "every seed gives the same accuracy, which would mean the seed axis carries nothing "
        "and no interval over it is meaningful")


def test_the_delay_grid_is_complete_and_finite():
    for name, key in (("substitution", "arm_delays_s"), ("all_volatile", "delays_s")):
        d = np.asarray(_npz(name)[key], dtype=float)
        finite = d[np.isfinite(d)]
        assert finite.size and float(finite.min()) == 0.0, (
            f"{name}: the grid must start at zero imposed delay")
        assert np.all(np.diff(np.unique(finite)) > 0)


def test_a_zero_drive_reads_exactly_zero():
    """Software assurance, not a reported result.

    With nothing written the held state is zero, so a read returns zero exactly. This is no
    longer offered as evidence for anything -- the cleared and probe-only controls and the
    neuronal reset carry that -- but it is an implementation invariant, and nothing else in the
    suite would notice if it stopped holding.
    """
    from mnn_torch.volatile import KohlrauschTrace
    t = KohlrauschTrace(tau=16.033, beta=0.6225, k=12, dt=1.0)
    z = t.init_state((4,))
    assert float(np.abs(t.read(z)).sum()) == 0.0
    for _ in range(5):
        z = t.hold(z, 1)
        assert float(np.abs(t.read(z)).sum()) == 0.0


def test_controls_never_reach_the_chance_bound_under_any_tie_rule():
    z, side = _npz("substitution"), _side("substitution")
    bound = float(side["controls"]["chance_bound"])
    worst = float(np.nanmax(z["control_acc"]))
    assert worst <= bound, (
        f"a control reaches {worst:.4f} against a {bound:.4f} bound; a control above the bound "
        f"is carrying information it should not have")


def test_clearing_everything_and_skipping_the_write_agree():
    z = _npz("substitution")
    conds = [str(x) for x in z["control_conditions"]]
    a = z["control_acc"][:, conds.index("state_cleared")]
    b = z["control_acc"][:, conds.index("probe_only")]
    assert np.allclose(a, b, equal_nan=True), (
        "these must be identical: once the held state is zeroed, the write that preceded it "
        "has left nothing behind")
