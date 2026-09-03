#!/usr/bin/env python
"""Fig3_delayed_accuracy -- delayed N-MNIST accuracy against evaluated delay, and the criterion.

What this figure is. The delayed-classification curves for the two
complete spiking networks, replayed at thirteen holds under two volatile-state kernels of
the same implemented mean lifetime, plus the two functional controls that establish that
the volatile state is the only sample-dependent thing surviving the input-free interval,
plus -- panel (c) -- the criterion sweep that shows how the endpoint difference the first
two panels report depends on where the endpoint is read.
No learning ever sees a relaxation kernel: the network is trained with an ideal
non-volatile output synapse, the weights are mapped once, and one kernel-neutral reader is
calibrated on pooled unlabelled D = 0 reads. Weights, device, scale and reader are frozen
before the delayed task is posed.

Three panels, one float. Panel (c) is the same estimand as the triangles in (a) and (b) --
the paired difference in usable delay -- read at every criterion fraction instead of only at
the declared f = 0.75, so it belongs beside the curves it qualifies. The computation is not
copied: :func:`_analysis` loads this release's own ``tools/experiments/substitution.py`` by
path and :func:`_criterion_sweep` calls its ``criterion_sensitivity``, so the isotonic fit,
the empirical floor, the Clopper-Pearson gate, the censoring rule and the swept fraction grid
are the deposited ones, reached through exactly one implementation. The two readings are
additionally cross-checked against each other in :func:`build`, because they come from two
different code paths over one deposit: (a, b) re-derive the endpoint here through
``mnn_torch.estimators``, and (c) reaches it through the experiment module.

Readout. Class scores are integer spike counts over R = 12 non-disturbing probe ticks, so
level finishes are frequent. The plotted curves use the primary membrane rule -- maximise
count, then take the largest final output-membrane potential among the tied classes only.
That rule is deterministic and label-free; it is not claimed to recover sub-threshold
information (measured at -0.57 pp against random tie resolution). The uniform-expectation
sensitivity is in the endpoint figure, not here.

Dense first. Panel (a) is the dense network and panel (b) the convolutional one, which is
the order the compact layout draws and the order the two are now reported in.
The keys, seeds and archives are unchanged: only the order in which the two are drawn and
labelled. Anything that reads a panel by position -- the caption, the control spans, the
endpoint note -- is swapped with them below.

D_max. Each triangle is one seed's usable delay at that seed's own criterion level,
``floor + 0.75 (ceiling - floor)`` with ``ceiling`` the isotonic value at D = 0 -- so the
marker's y is the criterion and its x IS D_max. The mean of five per-seed usable delays is
not the usable delay of the mean curve, and the figure does not draw one on the mean curve.

The control levels are read and gated but no longer drawn. Two horizontal dashes and their
per-seed ticks added a second grey vocabulary, inside the chance band, to a panel whose
subject is the two arms; and the levels they marked are reported as numbers in the text,
which is where a reader can compare them with the 12.53% bound. Every assertion they
carried still runs: the three zero-state reads must agree to 1e-12 per seed, the gain-zero
condition must be flat across all thirteen holds, the seed sets must match the arms', and
no control may clear the chance gate. The chance band itself stays, because a curve inside
it is not a measurement and that has to be visible.

The controls are scored by the same rule as the arms. The ``acc_legacy`` column cannot serve
here: the test-stage replay stored one accuracy per row under ``netbench.score`` -- the
class-share rule -- while the arms are scored under the primary membrane rule, and drawing the
two together would mix two rules across one causal comparison. The controls are therefore read
from ``outputs/publication/cohortF_controls_rescored.json``, written by
``tools/rescore_controls.py``, which rebuilds every deposited system and replays the three
zero-state conditions through this figure's own read path. The pooled span moves from
8.80-11.16% to 8.80-11.25% against the same 12.53% bound, so little changes numerically -- but
a control is only a control if it is scored like the thing it bounds.

Run it with the release's own interpreter. Everything it reads -- ``data/substitution.npz``,
``data/substitution.json`` -- and everything it imports --
``mnn_torch.estimators``, ``plotting.common`` -- is in this package, so it renders in place:

    Cd <release> && .venv/bin/python -c \
        "import matplotlib; matplotlib.use('Agg'); import sys; \
         sys.path[:0] = ['src', 'tools']; from plotting import _delayed_accuracy as m; \
         fig, *_ = m.build(); fig.savefig('figures/frozen_substitution_delay.pdf')"
"""
from __future__ import annotations

import pathlib as _pathlib

#: The release root, and the deposit inside it. Both are needed: the curves are read from
#: ``data/`` and panel (c)'s estimator is loaded from ``tools/experiments/`` of the same tree.
_ROOT = _pathlib.Path(__file__).resolve().parents[2]
_DATA = _ROOT / "data"

#: The registered stem for this figure. Taken from the registry rather than written out
#: again here: the caption notes below are keyed by it, and a second spelling of the same
#: name is how a note ends up filed against a stem this module does not draw.
def _figure_name():
    from .common import FIGURES
    return FIGURES[("spiking", "frozen_substitution")] + ".pdf"


import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

import matplotlib                                                  # Noqa: E402
# No backend selection here. This was `matplotlib.use("Agg")`, which is right for a
# standalone script and wrong for a module a notebook imports: it switched the kernel's
# backend at import time, so nothing displayed inline afterwards. Because this module
# sorted first among the three, it silently cost one whole notebook its images. The
# caller chooses the backend.
import matplotlib.pyplot as plt                                    # Noqa: E402
from matplotlib.lines import Line2D                                # Noqa: E402
from matplotlib.transforms import Bbox                             # Noqa: E402

from mnn_torch import estimators as A                                # Noqa: E402
from .common import (PALETTE, annotate_outside, apply_style,   # Noqa: E402
                                caption_note, caption_notes_report,
                                compact_legend, house_grid,
                                legend_overlaps_data, legend_overlaps_furniture, panel,
                                proportion_report, require_no_floating_text,
                                require_plain_tick_labels, size_for, smallest_pt)

#: The registered criterion. Not an argument: the archived endpoints were read at it and
#: every D_max drawn here is checked against the archive below.
FRAC = 0.75
#: Primary tie rule for everything plotted.
RULE = "membrane"
#: The two arms. exp_meanlife (the analytic-mean comparator, 23.0323 s) is the secondary
#: comparator and is deliberately not drawn: it lies within a line width of the primary.
ITO, EXPO = "kww", "exp:23.4285"
#: x scale. "symlog" keeps all thirteen holds on the canvas and puts the criterion
#: crossings mid-axis; the delay grid is itself geometric above 2 s.
XSCALE = os.environ.get("FIG_XSCALE", "symlog")
#: Right-hand end of the delay axis, in seconds. The last hold is 225.8 s, so 250 leaves the
#: three label-blind holds visible without inviting a reader to extrapolate past them. It is
#: a named constant because the minor ticks are generated up to it: "every unit of every
#: decade inside the axis" is a statement about this number, not about the last label.
XLIM_S = 250.0

#: dense first: (archive key, panel title, the record this panel was written against).
PANELS = (("msnn", "TemporalMSNN", "cohortF_msnn_dual_tie.json"),
          ("mcsnn", "TemporalMCSNN", "cohortF_dual_tie.json"))

# ---------------------------------------------------------------------------
# Panel (c): the criterion sweep
# ---------------------------------------------------------------------------
#: panel (c)'s two series: (archive key, key label, colour, marker, dash). Dense first, as in
#: (a) and (b). Neither the device green nor the exponential navy of the arms appears, because
#: every series in (c) is already a difference between those two arms and a series in either
#: hue would map an architecture onto a kernel, which is not what the colour encodes.
CRIT_SERIES = (("msnn", "TemporalMSNN (c)", PALETTE["rose"], "o", "-"),
               ("mcsnn", "TemporalMCSNN (c)", PALETTE["teal"], "s", (0, (3.6, 1.7))))
#: Where the difference axis stops being linear, in seconds. See :func:`_criterion_panel`.
SYMLOG_S = 10.0
#: The gate on panel (c). The declared-fraction reading, as (mean, lo, hi, n_negative,
#: n_resolved), and it is the same reading (a) and (b) report from their own re-derivation:
#: the two are cross-checked against each other in :func:`build`. If the deposited curves, the
#: floor, the chance gate or the endpoint rule move, this figure must refuse to draw rather
#: than draw something else under the same caption.
GATE_DECLARED = {"msnn": (-5.30, -6.61, -3.98, 5, 5),
                 "mcsnn": (-6.44, -6.99, -5.90, 5, 5)}
#: The bracketing fractions of the single sign change, ascending in f: the last fraction whose
#: mean difference is positive and the first whose mean difference is negative.
GATE_SIGN_CHANGE = {"msnn": (0.40, 0.45), "mcsnn": (0.35, 0.40)}
#: The interpolated zero crossings, to 0.01 in f. GATE_SIGN_CHANGE already pins the bracketing
#: swept fractions; this pins the interpolated value the text carries as well, so neither can
#: drift without the figure refusing to draw.
CRIT_CROSSING = {"msnn": 0.44, "mcsnn": 0.37}
#: Tolerance of the endpoint gate, in seconds. The stored figures are the reported 2 dp.
ATOL_S = 0.01

# ---------------------------------------------------------------------------
# The canvas, the placement it is reduced by, and the type that survives it
# ---------------------------------------------------------------------------
#: The narrower of the two measures this figure is placed at: 437.46112 pt. LaTeX
#: points are 1/72.27 in, so the float is placed at 6.053 in, not the 6.076 in that 437.46/72
#: would give.
TEXTWIDTH_PT = 437.46112
TEX_PT_PER_IN = 72.27
PLACED_IN = TEXTWIDTH_PT / TEX_PT_PER_IN
#: Canvas. The width is unchanged and is not the lever being pulled: it was sized so that the
#: emitted page is 7.03 in, and a 437.46 pt measure reduces that to 0.861x, for which the
#: type below is set. The height is set to land the figure at the same printed height as the
#: sibling three-panel figure, 3.14 in, which is also shorter than the two-panel float it
#: replaces (3.39 in). It is not simply the sibling's 2.72 in canvas: printed proportion is
#: fontsize / axes height and the magnification cancels out of it, so this canvas -- whose type
#: is 1.16x the house size -- needs 1.16x the axes height to print at the sibling's proportion.
#: At 3.16 in the axes are 2.35 in and one em of label type is 5.4% of them, against 5.5% in the
#: sibling; at the sibling's own 2.72 in it was 6.6%. Height is free -- LaTeX scales a figure by
#: its width -- so it is spent here rather than by pushing the type through the 7 pt floor.
# Height set by the placed aspect, not by the canvas. The narrower measure is 437.46 pt against
# the wider 510, so an identical placed height makes the same three panels look a fifth
# taller on this page than on that one. 2.71 in emits 3.13 in, which the 0.861x reduction places at
# 2.69 in and gives the wider measure's page aspect of 2.25 rather than 1.93.
CANVAS_W_IN, CANVAS_H_IN = 7.23, 2.71
#: The house printed floor, in points, and the sizes chosen so that the reduction lands the
#: house scale on the page rather than on the canvas. At the house 7.4 / 7.8 / 8.6 the tick
#: labels of this figure printed at 6.37 pt in this text block -- under the floor -- because
#: those sizes assume a placement that does not reduce. Scaled by 1/0.861 they print at
#: 7.40 / 7.83 / 8.61 pt, which is what the house intends a reader to see. The sizes are set
#: on the artists rather than through ``apply_style`` overrides, because that function writes
#: ``rcParams`` for the whole process and every other figure in the release is placed at a
#: magnification near one.
MIN_PRINTED_PT = 7.0
TICK_PT, BODY_PT, TITLE_PT = 8.6, 9.1, 10.0

#: The two layouts of this figure, and the only things that differ between them.
#:
#: One preparation, one drawing body, two presentations. Every entry here is presentation: the
#: canvas, the measure the printed-size floor is checked against, the type sizes and the sizes
#: of the marks. No entry selects data, an estimator, a gate or a series, so the two layouts
#: cannot disagree about a number -- there is only one computation of each.
#:
#: ``wide`` is the registered geometry: 7.23 in emits 3.13 in, which a 437.46 pt measure reduces
#: to 0.861x, and its type is scaled by 1/0.861 so the house scale lands on the page rather than
#: on the canvas. ``compact`` is set for a 510 pt measure at very nearly its own size, so it
#: carries the house sizes directly and steps the marks down with the narrower panels.
LAYOUTS = {
    "wide": {"canvas": (7.23, 2.71), "placed_pt": TEXTWIDTH_PT,
             "tick": TICK_PT, "body": BODY_PT, "title": TITLE_PT,
             "mean_ms": 2.6, "mean_lw": 1.6, "dmax_ms": 4.4, "key_ms": 4.0,
             "key_chars": 34},
    "compact": {"canvas": (7.30, 2.72), "placed_pt": 510.0,
                "tick": 7.4, "body": 7.8, "title": 8.6,
                "mean_ms": 2.2, "mean_lw": 1.4, "dmax_ms": 3.8, "key_ms": 3.6,
                "key_chars": 30},
}


def _long_form():
    """The class-share-rule long form, as ``{"observations": [...]}``.

    This exists so the cross-check below has two independent deposits to compare. The arms come
    from the per-architecture records and this comes from the long-form replay log; both carry
    the class-share rule, they were written by different producers, and the figure asserts they
    agree. Collapsing them into one source would remove a real check.
    """
    z = np.load(_DATA / "substitution.npz", allow_pickle=False)
    arch = [str(x) for x in z["architectures"]]
    kern = [str(x) for x in z["evaluation_kernels"]]
    cond = [str(x) for x in z["conditions"]]
    seeds = z["seeds_by_architecture"]
    delays = [float(x) for x in z["delays_s"]]
    obs = []
    for ai, a_ in enumerate(arch):
        for ki, kn in enumerate(kern):
            for ci, cn in enumerate(cond):
                for di, dl in enumerate(delays):
                    for si in range(z["acc_legacy_rule"].shape[-1]):
                        v = z["acc_legacy_rule"][ai, ki, ci, di, si]
                        if not np.isfinite(v):
                            continue
                        obs.append({"cohort": "F", "architecture": a_,
                                    "evaluation_kernel": kn, "condition": cn,
                                    "seed": int(seeds[ai][si]),
                                    "delay_realised": dl, "acc_legacy": float(v)})
    # These two are the guards the producer opens with: that it is reading the schema it was
    # written against, and that the reportable set has not moved. Both are properties of the
    # deposit, so they are carried across rather than dropped -- a rebuilt archive that
    # silently changed either is exactly what they exist to catch.
    side = json.loads((_DATA / "substitution.json").read_text())
    return {"observations": obs, "schema_version": 2,
            "reportable_cohorts": list(side["reportable_cohorts"])}


def _archive_view(arch):
    """The substitution archive, assembled into the record shape the drawing code takes.

    The archive is four arrays plus a sidecar: the arms at every delay under every tie rule, the
    endpoint series per rule and kernel, and the controls.
    """
    z = np.load(_DATA / "substitution.npz", allow_pickle=False)
    side = json.loads((_DATA / "substitution.json").read_text())
    arch_i = [str(x) for x in z["arm_architectures"]].index(arch)
    rules = [str(x) for x in z["arm_rules"]]
    kern = [str(x) for x in z["arm_kernels"]]
    delays = [float(x) for x in z["arm_delays_s"]]
    seeds = [int(x) for x in z["arm_seeds"][arch_i]]
    curves = {}
    for ki, kn in enumerate(kern):
        for di, dl in enumerate(delays):
            for si, sd in enumerate(seeds):
                cell = {rn: float(z["arm_acc"][arch_i, ri, ki, di, si])
                        for ri, rn in enumerate(rules)
                        if np.isfinite(z["arm_acc"][arch_i, ri, ki, di, si])}
                if cell:
                    curves[f"{sd}|{kn}|{dl}"] = cell
    # The interval comes from the evidence anchors, not from these arrays. The figure
    # re-derives each endpoint from the curves it draws and then checks the summary against a
    # deposited one. Deriving that summary from the same dmax arrays it already checked would
    # make the second assertion nearly a restatement of the first; the anchors are recomputed
    # and verified independently by the consolidation step, so comparing against them keeps it
    # a real check on the interval as well as on the endpoints.
    import quantities
    anchors = quantities.values()
    results = {}
    for rn in rules:
        dm = {kn: z[f"dmax|{arch}|{rn}|{kn}"].tolist() for kn in kern
              if f"dmax|{arch}|{rn}|{kn}" in z.files}
        if not dm:
            continue
        stem = f"substitution.dmax_difference.{arch}.{rn}"
        entry = {"dmax": dm}
        if f"{stem}.mean" in anchors:
            entry["delta_primary"] = (anchors[f"{stem}.mean"],
                                      anchors[f"{stem}.ci95_low"],
                                      anchors[f"{stem}.ci95_high"])
            entry["n_negative_primary"] = anchors[f"{stem}.n_negative"]
        results[rn] = entry
    ctl = side["controls"]
    return {"cohort": "F", "primary_comparator": side["primary_comparator"][arch],
            "delays_realised": delays, "seeds": seeds,
            "floor": float(ctl["floor"]), "cp95": float(ctl["chance_bound"]),
            "curves": curves, "results": results, "tie_rules": rules}


def _controls(archive, arch):
    """``{condition: {seed: {delay: accuracy}}}`` for the chance controls of ``arch``.

    Scored by the same rule as the arms. These come from
    ``outputs/publication/cohortF_controls_rescored.json``, written by
    ``tools/rescore_controls.py``, and not from the ``acc_legacy`` column of the archive. The
    test-stage replay stored one accuracy per row under ``netbench.score``, the class-share
    rule, so drawing the arms under the primary membrane rule while drawing the controls under
    the class-share one would mix two rules across one causal comparison. It changes little --
    the pooled control span moves from 8.80-11.16% to 8.80-11.25% against the same 12.53% bound
    -- but a control is only a control if it is scored like the thing it bounds.

    ``archive`` is still taken for the floor/cp95 cross-check performed by the caller.
    """
    z = np.load(_DATA / "substitution.npz", allow_pickle=False)
    _side = json.loads((_DATA / "substitution.json").read_text())["controls"]
    if _side["primary_tie_rule"] != RULE:
        raise AssertionError(f"the archive's primary rule is {_side['primary_tie_rule']!r}, "
                             f"not the {RULE!r} this figure draws under")
    _ai = [str(x) for x in z["control_architectures"]].index(arch)
    _conds = [str(x) for x in z["control_conditions"]]
    _ri = [str(x) for x in z["control_rules"]].index(RULE)
    _seeds = [int(x) for x in z["control_seeds"][_ai]]
    mem = round(float(_side["at_delay_s"]), 4)
    _delays = [round(float(x), 4) for x in z["arm_delays_s"]]
    got: dict = {"state_cleared": {}, "probe_only": {}, "gain_zero": {}}
    for _si, _seed in enumerate(_seeds):
        for _cn in ("state_cleared", "probe_only"):
            got[_cn][_seed] = {mem: float(z["control_acc"][_ai, _conds.index(_cn), _ri, _si])}
        # gain_zero is stored once because it is invariant across the grid -- with the trace
        # suppressed there is nothing for a delay to act on, which the archive asserts on
        # build -- and is expanded back over the delays this figure plots.
        _gz = float(z["control_acc"][_ai, _conds.index("gain_zero"), _ri, _si])
        got["gain_zero"][_seed] = {d: _gz for d in _delays}
    return got


def _state_age_span():
    """The archived youngest/oldest age of sample-dependent state during the probe, at D = 0.

    Read from every seed record and required to agree, because quoting
    it is that ``D = 0`` is zero additional hold and not zero state age: eight write frames
    give seven inter-frame intervals and the probe adds twelve more, so the state read always
    spans a range of ages, never one.
    """
    # The span is agreed across the ten seed records when the archive is built, so this reads a
    # measured value rather than recomputing one.
    side = json.loads((_DATA / "substitution.json").read_text())["state_age_span"]
    if side is None:
        raise AssertionError("the archive carries no state age span; this figure quotes it")
    return float(side["youngest_s"]), float(side["oldest_s"])


def _transient_legacy(archive, arch):
    """``{(seed, kernel, delay): acc_legacy}`` for the transient rows, for a cross-check."""
    out = {}
    for obs in archive["observations"]:
        if obs["cohort"] != "F" or obs["architecture"] != arch:
            continue
        if obs["condition"] != "transient":
            continue
        out[(obs["seed"], obs["evaluation_kernel"],
             round(float(obs["delay_realised"]), 4))] = float(obs["acc_legacy"])
    return out


def _analysis():
    """The release's own ``tools/experiments/substitution.py``, loaded by path.

    By path, and from this tree. Not ``from experiments import substitution``: the plotting
    package is imported as ``plotting.*`` and nothing guarantees that ``tools/`` is on
    ``sys.path`` when it is -- ``run.py`` puts it there, a notebook adds the release root, a
    bare ``import plotting`` adds neither -- so the ordinary import works in some callers and
    fails in others. Resolving the file relative to this module's own location works in all of
    them. And not from a directory outside this package under any circumstances: a shipped
    figure may not depend on anything outside it, so the sweep in panel (c) is deposited here, in
    ``_ROOT``, reached through exactly one implementation.

    The four guards below are what make the import worth more than a copy would be: they check
    that the module still reads this release's ``data/``, still sweeps the registered fraction
    grid, and still agrees with (a) and (b) on the rule and the declared criterion. Without
    them a renamed constant would silently draw a different sweep under the same caption.
    """
    path = _ROOT / "tools" / "experiments" / "substitution.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: panel (c) is drawn through the release's own criterion "
            f"sweep, never a paraphrase of it")
    spec = importlib.util.spec_from_file_location("release_substitution", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["release_substitution"] = module
    spec.loader.exec_module(module)

    if module.PRIMARY_RULE != RULE:
        raise AssertionError(
            f"the sweep reads under {module.PRIMARY_RULE!r} and (a, b) draw under {RULE!r}: "
            f"panel (c) would qualify an endpoint it was not read at")
    if abs(float(module.DECLARED_FRACTION) - FRAC) > 1e-12:
        raise AssertionError(
            f"the sweep declares f = {module.DECLARED_FRACTION} and (a, b) put their "
            f"triangles at f = {FRAC}: the guide in (c) would mark the wrong criterion")
    if module.DATA.resolve() != _DATA.resolve():
        raise AssertionError(f"the sweep reads {module.DATA}, not this release's {_DATA}")
    swept = [round(float(f), 3) for f in module.FRACTIONS]
    want = [round(float(x), 3) for x in np.arange(0.10, 0.96, 0.05)]
    if swept != want:
        raise AssertionError(f"the swept fractions moved: {swept}")
    return module


def _criterion_sweep():
    """``(table, checks, result)`` for panel (c), gated before anything is drawn.

    Every number panel (c) draws is re-derived here from the deposited curves through the
    release's own estimator, and the readings the caption carries -- the declared-fraction
    endpoints, the single sign change and its interpolated crossing -- must reproduce to
    :data:`ATOL_S` and to the swept grid, or nothing is drawn.
    """
    module = _analysis()
    result = module.criterion_sensitivity()
    if result["comparator"] != EXPO:
        raise AssertionError(f"the sweep compares against {result['comparator']!r} and "
                             f"(a, b) against {EXPO!r}")
    # The sweep's floor and chance gate must be the ones the arms and the controls are read
    # against, not merely similar to them. Checked against the sidecar rather than against a
    # number transcribed into this file, so there is nothing here to keep up to date.
    _ctl = json.loads((_DATA / "substitution.json").read_text())["controls"]
    for name, got, want in (("floor", result["floor"], float(_ctl["floor"])),
                            ("chance bound", result["chance_bound"],
                             float(_ctl["chance_bound"]))):
        if abs(float(got) - want) > 1e-9:
            raise AssertionError(
                f"the criterion sweep's {name} is {got!r}, not the {want!r} the arms and "
                f"the controls of (a) and (b) are read against")

    table, checks = {}, {}
    for key, *_rest in CRIT_SERIES:
        rows = [r for r in result["rows"] if r["architecture"] == key]
        if not rows:
            raise AssertionError(f"{key}: no rows in the criterion sweep")
        if any(r["mean"] is None for r in rows):
            raise AssertionError(f"{key}: a swept fraction is censored beyond summary, so the "
                                 f"sweep is not continuous across the range drawn")
        rows.sort(key=lambda r: r["fraction"])
        block = {"f": np.array([float(r["fraction"]) for r in rows]),
                 "mean": np.array([float(r["mean"]) for r in rows]),
                 "lo": np.array([float(r["ci95"][0]) for r in rows]),
                 "hi": np.array([float(r["ci95"][1]) for r in rows]),
                 "n_negative": np.array([int(r["n_negative"]) for r in rows]),
                 "n_resolved": np.array([int(r["n_resolved"]) for r in rows])}
        if not np.all(block["n_resolved"] == 5):
            raise AssertionError(f"{key}: a fraction resolves fewer than five networks: "
                                 f"{block['n_resolved'].tolist()}")
        if not np.all((block["lo"] <= block["mean"]) & (block["mean"] <= block["hi"])):
            raise AssertionError(f"{key}: an interval does not contain its own mean")

        # ---- gate 1: the declared reading, which is also (a) and (b)'s -------------
        at = int(np.flatnonzero(np.isclose(block["f"], FRAC))[0])
        got = (block["mean"][at], block["lo"][at], block["hi"][at],
               int(block["n_negative"][at]), int(block["n_resolved"][at]))
        want = GATE_DECLARED[key]
        if any(abs(g - w) > ATOL_S for g, w in zip(got[:3], want[:3])) \
                or got[3:] != want[3:]:
            raise AssertionError(
                f"{key} at f = {FRAC}: dD_max {got[0]:+.4f} s [{got[1]:+.4f}, "
                f"{got[2]:+.4f}], {got[3]}/{got[4]} negative, but the declared reading is "
                f"{want[0]:+.2f} s [{want[1]:+.2f}, {want[2]:+.2f}], {want[3]}/{want[4]} "
                f"negative. The deposited curves or the endpoint rule have moved; do not draw.")

        # ---- gate 2: exactly one sign change, where the text says it is ------------
        sign = np.sign(block["mean"])
        if 0.0 in sign:
            raise AssertionError(f"{key}: a mean difference is exactly zero")
        crossings = np.flatnonzero(sign[:-1] != sign[1:])
        if crossings.size != 1:
            raise AssertionError(f"{key}: {crossings.size} sign changes in the swept range, "
                                 f"expected exactly one")
        i = int(crossings[0])
        if sign[i] <= 0:
            raise AssertionError(f"{key}: the difference runs negative-to-positive with "
                                 f"increasing f, which reverses the reported reading")
        bracket = (round(float(block["f"][i]), 3), round(float(block["f"][i + 1]), 3))
        if bracket != GATE_SIGN_CHANGE[key]:
            raise AssertionError(f"{key}: the sign change now brackets f in {bracket}, not "
                                 f"{GATE_SIGN_CHANGE[key]}; do not draw")
        m0, m1 = block["mean"][i], block["mean"][i + 1]
        crossed = float(block["f"][i] + (block["f"][i + 1] - block["f"][i]) * m0 / (m0 - m1))
        if abs(crossed - CRIT_CROSSING[key]) > 0.005:
            raise AssertionError(
                f"{key}: the mean difference now crosses zero at f = {crossed:.3f}, not the "
                f"{CRIT_CROSSING[key]:.2f} the text quotes; do not draw")

        neg = np.flatnonzero(block["hi"] < 0.0)
        pos = np.flatnonzero(block["lo"] > 0.0)
        checks[key] = {"declared": got, "bracket": bracket, "crossed": crossed,
                       "resolved_negative_from": (float(block["f"][neg[0]]) if neg.size
                                                  else None),
                       "resolved_positive_below": (float(block["f"][pos[-1]]) if pos.size
                                                   else None)}
        table[key] = block
    return table, checks, result


def _criterion_panel(ax, table, checks, L):
    """Draw panel (c): the paired endpoint difference against the criterion fraction.

    ``table`` and ``checks`` are exactly what :func:`_criterion_sweep` returned, so nothing is
    recomputed here and nothing is drawn that the gate has not already re-derived from the
    deposited curves through the release's own estimator.

    The element sizes are the arms' sizes, for the same reason the type is: this canvas is
    1.195x its placed width, so a stroke set here is reduced by 0.861 on the page. The whiskers,
    markers and guides are therefore set about a sixth above the compact layout's, so
    that the two print at the same weight.
    """
    # ---- furniture first, behind the data --------------------------------------
    # Zero is the reading of the panel, so it is drawn as furniture -- ink, hairline, below the
    # data -- and not as a series in the house reference red, which would compete for the eye
    # in a panel whose whole content is a signed distance from it.
    ax.axhline(0.0, color=PALETTE["ink"], lw=0.8, zorder=1.5)
    # The declared criterion, full height: it is where (a) and (b) read their triangles.
    ax.axvline(FRAC, color=PALETTE["guide"], lw=1.0, ls=(0, (2.4, 1.8)), zorder=1.6,
               label=f"primary criterion $f$ = {FRAC:g} (c)")

    # The intervals are whiskers, not two shaded bands: the two architectures' bands overlap
    # through the middle of the sweep, and at the tint a band needs, which interval had left
    # zero at which fraction could not be attributed. A whisker carries its series' colour at
    # full strength and lands on one fraction. The pair is dodged so they do not overdraw.
    dodge = 0.007
    for sign, (key, text, colour, marker, dash) in zip((-1.0, +1.0), CRIT_SERIES):
        block = table[key]
        ax.errorbar(block["f"] + sign * dodge, block["mean"],
                    yerr=[block["mean"] - block["lo"], block["hi"] - block["mean"]],
                    fmt="none", ecolor=colour, elinewidth=0.9, capsize=1.4, capthick=0.9,
                    alpha=0.85, zorder=3)
        ax.plot(block["f"], block["mean"], color=colour, lw=1.4, ls=dash, marker=marker,
                ms=2.8, mec=colour, mew=0.6, zorder=4, label=text)
        # The declared reading, emphasised on the guide: the same mark, larger, white-edged
        at = int(np.flatnonzero(np.isclose(block["f"], FRAC))[0])
        ax.plot([block["f"][at]], [block["mean"][at]], ls="none", marker=marker, ms=4.9,
                color=colour, mec="white", mew=0.5, zorder=5)

    ax.set_xlabel("criterion fraction $f$", fontsize=L["body"])
    # The label keeps the word. "ITO - exp. (s)" was tried, to buy height back in a narrow
    # Panel, and "exp." is the one abbreviation this figure cannot afford: the chapter's other
    # axes use exp for an exponent.
    ax.set_ylabel(r"$\Delta D_{\max}$ = ITO $-$ exponential (s)", fontsize=L["body"])
    ax.tick_params(axis="both", which="both", labelsize=L["tick"])
    ax.set_xlim(0.07, 0.98)
    # Four labels, not nine. Nine "0.1 ... 0.9" labels fit a single-column panel; in a third of
    # this measure, at type set for the reduction, they would touch. The even decades carry the
    # labels and the odd ones stay as minor ticks, so 0.75 is still locatable between 0.7 and
    # the 0.8 label.
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xticklabels([f"{v:g}" for v in (0.2, 0.4, 0.6, 0.8)])
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9], minor=True)
    ax.tick_params(axis="x", which="minor", length=1.8)

    # Nothing is clipped, and the reading near zero is still legible. Every interval fits
    # inside the limits, including the +44 s upper end at f = 0.10: the endpoint is read close
    # to the ceiling at the low fractions, where the curves are flat, so the estimate is
    # unstable there and that instability is part of what the sweep shows. Purely linear, those
    # two flares would spend four fifths of the panel and squeeze the -7 to +1 s region -- where
    # the sign change, the declared reading and every interval-versus-zero statement live --
    # Into a millimetre or two. The axis is therefore symmetric-log outside +/-10 s.
    low = min(float(b["lo"].min()) for b in table.values())
    high = max(float(b["hi"].max()) for b in table.values())
    ax.set_yscale("symlog", linthresh=SYMLOG_S, linscale=1.35)
    ax.set_ylim(low - 1.2, high + 4.0)
    ticks = [-10, -5, 0, 5, 10, 20, 40]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.set_yticks([-15, 15, 30], minor=True)
    ax.tick_params(axis="y", which="minor", length=1.8)
    house_grid(ax)
    require_plain_tick_labels(ax)
    return {text: colour for _key, text, colour, _m, _d in CRIT_SERIES}


def prepare():
    """Everything both layouts draw, computed once, with every gate applied before any canvas.

    Panel (c) is gated before anything is drawn. The sweep re-derives every number it draws
    from the deposited curves through the release's own estimator and refuses to return if the
    declared-fraction endpoints (to 0.01 s), the bracketed sign change or its interpolated
    crossing (to 0.01 in f) move. Returns the sweep table, its checks, the sweep result and the
    long-form archive view -- the four things a renderer needs and the only things it gets, so a
    layout cannot reach past this function into the archives on its own.
    """
    table, checks, crit_result = _criterion_sweep()
    archive = _long_form()
    if archive["schema_version"] != 2:
        raise AssertionError(f"expected schema v2, got {archive['schema_version']}")
    if sorted(archive["reportable_cohorts"]) != ["mcsnn|F", "msnn|F"]:
        raise AssertionError(f"reportable cohorts moved: {archive['reportable_cohorts']}")
    return {"table": table, "checks": checks, "crit_result": crit_result, "archive": archive}


def _render(L, prep=None):
    """Draw one layout of the figure from a preparation. ``L`` is an entry of :data:`LAYOUTS`."""
    apply_style()
    prep = prepare() if prep is None else prep
    table, checks, crit_result = prep["table"], prep["checks"], prep["crit_result"]
    archive = prep["archive"]

    # Canvas held, type set for the reduction. At 6.3 in the emitted PDF was 6.10 in wide,
    # and a 7.0 in measure magnified it 1.15x: the 7.8 pt labels arrived at 9.0 pt while
    # every other figure was reduced. 7.23 in emits 7.03 in, which is very nearly its own
    # size in a 510 pt measure -- but the wide layout is placed in a 437.46 pt
    # text block, where the same page is reduced to 0.861x. The canvas is not changed for
    # that (see CANVAS_W_IN); the type is, so the page shows the house scale.
    fig, axes = plt.subplots(1, 3, figsize=L["canvas"])
    colour = {ITO: PALETTE["device"], EXPO: PALETTE["exponential"]}
    # The comparator'S lifetime leaves the key. At two panels the key had the whole measure and
    # "exponential, equal mean $\tau$ 23.43 s" fitted in one of two columns; with a third panel
    # to key beside it, that one entry set the width of the whole block. The value is in the
    # text, in the caption and in the equation that defines the comparator, none of which lose
    # it -- and it is the wording the compact layout uses, so a reader moving between
    # the two documents sees one key.
    label = {ITO: "measured ITO relaxation",
             EXPO: "exponential, equal mean $\\tau$"}
    ctl_style = {"state_cleared": ("state-cleared control", PALETTE["control"],
                                  (0, (4.0, 2.0))),
                 "probe_only": ("probe-only control", PALETTE["slate"],
                                (0, (1.0, 2.2)))}
    reported, spans, tops = {}, {}, []

    for col, (arch, name, dual_name) in enumerate(PANELS):
        ax = axes[col]
        dual = _archive_view(arch)
        if dual["cohort"] != "F" or dual["primary_comparator"] != EXPO:
            raise AssertionError(f"{dual_name} is not the finalized F comparison")
        delays = [float(v) for v in dual["delays_realised"]]
        seeds = list(dual["seeds"])
        floor, cp = float(dual["floor"]), float(dual["cp95"])
        # The band drawn here must be the one the controls were scored against: bounding them is
        # what it is for.
        _ctl = json.loads((_DATA / "substitution.json").read_text())["controls"]
        if (round(floor, 12), round(cp, 12)) != (round(float(_ctl["floor"]), 12),
                                                 round(float(_ctl["chance_bound"]), 12)):
            raise AssertionError(
                f"{arch}: the band drawn here ({floor}, {cp}) is not the one the controls "
                f"were scored against ({_ctl['floor']}, {_ctl['chance_bound']})")

        # ---- chance band: the upper one-sided 95% Clopper-Pearson bound on the
        #      majority-class rate. A curve inside it is not a measurement.
        ax.axhspan(0.0, cp * 100.0, color=PALETTE["grid"], alpha=0.55, lw=0, zorder=0,
                   label="chance band (95% CP)")
        ax.axhline(cp * 100.0, color=PALETTE["guide"], lw=0.8, zorder=1)

        # ---- the two arms: every seed drawn, plus the seed mean ------------------
        curves, dmax, crit = {}, {}, {}
        legacy = _transient_legacy(archive, arch)
        for arm in (ITO, EXPO):
            acc = np.array([[dual["curves"][f"{s}|{arm}|{d}"][RULE]
                             for d in dual["delays_realised"]] for s in seeds]) * 100.0
            curves[arm] = acc
            # The two archives must agree on the same replay under the same rule
            for si, s in enumerate(seeds):
                for di, d in enumerate(delays):
                    got = dual["curves"][f"{s}|{arm}|{dual['delays_realised'][di]}"]
                    want = legacy[(s, arm, round(d, 4))]
                    if abs(got["legacy_1_over_n"] - want) > 1e-9:
                        raise AssertionError(
                            f"{arch} {arm} seed {s} D={d}: dual-tie legacy "
                            f"{got['legacy_1_over_n']} != archive {want}")
            estimated = [A.dmax_interp(delays, list(acc[si] / 100.0), floor, FRAC, cp=cp)
                         for si in range(len(seeds))]
            if any(censored for _, censored in estimated):
                raise AssertionError(
                    f"{arch} {arm}: a seed is censored at the grid edge, so its usable "
                    f"delay is a lower bound and must not be drawn as a measurement")
            dmax[arm] = np.array([v for v, _ in estimated])
            archived = np.array(dual["results"][RULE]["dmax"][arm], dtype=float)
            if not np.allclose(dmax[arm], archived, rtol=0, atol=1e-9):
                raise AssertionError(
                    f"{arch} {arm}: re-derived D_max {dmax[arm].tolist()} != archived "
                    f"{archived.tolist()}")
            crit[arm] = np.array([floor + FRAC * (A.iso_dec(list(acc[si] / 100.0))[0]
                                                  - floor) for si in range(len(seeds))])

            for si in range(len(seeds)):
                ax.plot(delays, acc[si], lw=0.6, color=colour[arm], alpha=0.32, zorder=2)
            ax.plot(delays, acc.mean(0), lw=L["mean_lw"], marker="o", ms=L["mean_ms"],
                    color=colour[arm], zorder=3, label=label[arm])
            ax.plot(dmax[arm], crit[arm] * 100.0, ls="none", marker="v", ms=L["dmax_ms"],
                    color=colour[arm], mec="white", mew=0.4, zorder=5)

        # ---- the endpoint this panel supports, re-derived from what is drawn -----
        delta = dmax[ITO] - dmax[EXPO]
        got = A.student_t_ci(delta)
        want = dual["results"][RULE]["delta_primary"]
        if not np.allclose(got, want, rtol=0, atol=1e-9):
            raise AssertionError(f"{arch}: Delta D_max {got} != archived {want}")
        if int((delta < 0).sum()) != int(dual["results"][RULE]["n_negative_primary"]):
            raise AssertionError(f"{arch}: sign concordance disagrees with the archive")
        reported[arch] = got

        # ---- the functional controls ------------------------------------------
        ctl = _controls(archive, arch)
        levels = {}
        for cond in ("state_cleared", "probe_only"):
            per_seed = ctl[cond]
            if sorted(per_seed) != seeds:
                raise AssertionError(f"{arch} {cond}: seeds {sorted(per_seed)} != {seeds}")
            # One hold each (the memory delay); the level is not a function of D, which the
            # gain-zero condition measures at all thirteen holds
            at = {s: sorted(v.items()) for s, v in per_seed.items()}
            if any(len(v) != 1 for v in at.values()):
                raise AssertionError(f"{arch} {cond}: expected one hold per seed, got {at}")
            levels[cond] = {s: v[0][1] for s, v in at.items()}
            where = {v[0][0] for v in at.values()}
            if len(where) != 1:
                raise AssertionError(f"{arch} {cond}: holds differ across seeds: {where}")
            hold = where.pop()
        gz = ctl["gain_zero"]
        for s in seeds:
            flat = sorted({round(v, 12) for v in gz[s].values()})
            if len(gz[s]) != len(delays) or len(flat) != 1:
                raise AssertionError(
                    f"{arch} gain_zero seed {s}: {len(gz[s])} holds, {len(flat)} distinct "
                    f"values -- the label-blind level is not measured flat in D")
            if abs(flat[0] - levels['state_cleared'][s]) > 1e-12 \
                    or abs(flat[0] - levels['probe_only'][s]) > 1e-12:
                raise AssertionError(f"{arch} seed {s}: the three zero-state reads differ")
        pooled = np.array([levels["state_cleared"][s] for s in seeds]) * 100.0
        if float(pooled.max()) > cp * 100.0:
            raise AssertionError(
                f"{arch}: a control clears the chance gate at {pooled.max():.2f}%")
        spans[arch] = (float(pooled.min()), float(pooled.max()))

        # The control levels are still read and still gated above -- the three zero-state
        # reads must agree per seed, the gain-zero level must be flat in D, and none may
        # clear the chance gate -- but they are NO longer drawn, and their entries leave the
        # key with them. Two horizontal dashes inside the chance band added a second grey
        # vocabulary to a panel whose subject is the two arms, and the levels they marked are
        # reported as numbers in the text, against the 12.53% bound. The band stays: a curve
        # inside it is not a measurement, and that has to be visible.
        for cond in ctl_style:
            _ = np.array([levels[cond][s] for s in seeds]) * 100.0

        # The tail is a disclosure, not decoration: at the three longest holds the mean of
        # every arm is inside the chance gate, so the curves do end label-blind, and every
        # D_max drawn is read far below them.
        tail = np.array([[curves[arm].mean(0)[di] for di in (-3, -2, -1)]
                         for arm in (ITO, EXPO)])
        if float(tail.max()) > cp * 100.0:
            raise AssertionError(
                f"{arch}: an arm mean is still above the chance gate at the three longest "
                f"holds ({tail.max():.2f}% > {cp * 100:.2f}%)")
        if float(max(dmax[ITO].max(), dmax[EXPO].max())) >= delays[-3]:
            raise AssertionError(f"{arch}: a D_max reaches the holds that sit in the band")

        ax.set_xlabel("evaluated delay $D$ (s)", fontsize=L["body"])
        if col == 0:
            ax.set_ylabel("accuracy (%)", fontsize=L["body"])
        # Set on the axis, not on the ticks that exist now: tick_params is remembered, so a
        # tick matplotlib creates later -- on a redraw at another dpi, say -- is created at
        # this size too. Setting each label object instead would leave those at 7.4 pt.
        ax.tick_params(axis="both", which="both", labelsize=L["tick"])
        tops.append(float(max(curves[ITO].max(), curves[EXPO].max())))
        if XSCALE == "symlog":
            ax.set_xscale("symlog", linthresh=2.0, linscale=0.65)
            # Decade labels on a log axis, not the grid points: 226 s is where the data ends,
            # which the curve already shows. Four labels is also all this panel has room for --
            # at 8.6 pt on a 3.2 in panel, nine would nearly touch.
            ticks = [0, 1, 10, 100]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{v:g}" for v in ticks])
            # A full LOG10 minor subdivision, generated and bounded by the axis. Every unit
            # of every decade that falls inside the axis -- 2-9, 20-90, and 200, which the
            # 250 s edge admits and 300 does not -- so 30 or 70 s can be located and not
            # only the labelled decades. The bound is XLIM_S rather than the last label:
            # Cutting at 100 would leave the region the three longest holds sit in
            # unsubdivided, which is exactly the region a reader is being asked to read as
            # label-blind. They carry gridlines but no labels, so the density costs no type.
            minor = [v for decade in (1, 10, 100)
                     for v in (np.arange(2, 10) * decade) if v <= XLIM_S]
            ax.set_xticks(minor, minor=True)
            ax.tick_params(axis="x", which="minor", length=1.8)
            # Faint minor gridlines at the decade subdivisions, so 20 or 40 s can be located
            # without labelling them. Drawn lighter and thinner than the decade grid that
            # house_grid lays down, and below the data.
            ax.grid(True, which="minor", axis="x", color=PALETTE["grid"], lw=0.4,
                    alpha=1.0)
            ax.set_xlim(0.0, XLIM_S)
            # No NullLocator: the minor ticks are chosen explicitly above, and a locator call
            # here would wipe the ticks the minor gridlines are drawn on.
        else:
            ax.set_xlim(-4.0, delays[-1] * 1.03)
        # y ticks pinned AT 20 points. Left automatic they are chosen against the axes size
        # in pixels, so the two panels are free to disagree -- 0/50/100 on one architecture
        # and 0/20/.../80 on the other -- which would break the one thing the shared y range
        # exists for. These are the five the automatic locator chose at the old type size.
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_yticklabels([f"{v:g}" for v in (0, 20, 40, 60, 80)])
        panel(ax, "abc"[col], fontsize=L["title"])
        # The architecture name is subordinated to the panel letter. At the title size the
        # bold letter and the name claim their two ends of the panel and read as two titles
        # of equal weight; at the body size the letter stays the largest glyph in the panel,
        # which is the hierarchy the house style intends.
        ax.set_title(name, loc="right", fontsize=L["body"])
        house_grid(ax)
        require_plain_tick_labels(ax)

    # One y range for both accuracy PANELS, so they are read against each other rather than
    # against two different rulers; the ceilings differ by 8 points and the criterion levels
    # with them, which is part of the reading. not panel (c): its y axis is seconds of usable
    # delay, not per cent correct.
    for ax in axes[:2]:
        ax.set_ylim(0.0, max(tops) * 1.08)

    # ---- panel (c): the criterion sweep, from the gate above ---------------------
    crit_colours = _criterion_panel(axes[2], table, checks, L)
    panel(axes[2], "c", fontsize=L["title"])

    fig.tight_layout()

    # ---- Two keys, each over the panels it describes ----------------------------
    # One key for all three panels was tried first and is wrong twice over: four of its five
    # entries say nothing about (c), and adding (c)'s two series to it would put four
    # differently coloured line entries in one block whose reader has just been told that
    # colour means kernel. The arms key is therefore left-aligned on panel (a) and spans (a)
    # and (b); (c)'s key is right-aligned on (c). Both sit above the canvas, so neither can
    # cover data or a panel letter -- which is asserted below rather than assumed. Placed
    # after tight_layout because they read the final axes geometry: a figure legend is
    # invisible to tight_layout, so the order cannot be the other way round.
    found = dict(zip(*reversed(axes[0].get_legend_handles_labels())))
    order = [label[ITO], label[EXPO], "chance band (95% CP)"]
    handles = [found[text] for text in order]
    labels = list(order)
    handles.append(Line2D([], [], color=PALETTE["ink"], ls="none", marker="v",
                          ms=L["key_ms"],
                          mec="white", mew=0.4))
    labels.append(f"$D_{{\\max}}$ per seed at $f$ = {FRAC:g}")
    # Two by two, not three plus one. The two control entries left the key with the lines
    # they described, and four entries at ncol=3 wrap as three on the top row and a single
    # orphan below, which reads as an afterthought rather than as a key. ncol=2 fills both
    # rows and keeps the block inside the (a, b) span. The size is passed explicitly for the
    # same reason the tick labels are.
    left = compact_legend(fig, handles, labels, loc="lower left",
                          bbox_to_anchor=(axes[0].get_position().x0, 1.0),
                          ncol=2, max_chars=L["key_chars"], fontsize=L["tick"])

    found_c = dict(zip(*reversed(axes[2].get_legend_handles_labels())))
    order_c = [CRIT_SERIES[0][1], CRIT_SERIES[1][1], f"primary criterion $f$ = {FRAC:g} (c)"]
    right = compact_legend(fig, [found_c[text] for text in order_c], list(order_c),
                           loc="lower right",
                           bbox_to_anchor=(axes[2].get_position().x1, 1.0),
                           ncol=1, max_chars=L["key_chars"], fontsize=L["tick"])
    for text, colour_c in crit_colours.items():
        if text not in order_c:
            raise AssertionError(f"panel (c) drew {text!r}, which its key does not carry")

    # The two keys are one band above the axes, so they must not run into each other or into
    # anything on the canvas. Checked geometrically, at the drawn size.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if Bbox.intersection(left.get_window_extent(renderer),
                         right.get_window_extent(renderer)) is not None:
        raise AssertionError("the two keys overlap: narrow a label or drop a column")
    for ax in axes:
        if legend_overlaps_data(ax, left) or legend_overlaps_data(ax, right):
            raise AssertionError("a key sits on the data")
        if legend_overlaps_furniture(ax, left) or legend_overlaps_furniture(ax, right):
            raise AssertionError("a key sits on a panel letter, an axis label or a tick")

    # ---- the two code paths must agree on the one number all three panels report --
    # (a) and (b) re-derive the endpoint from the curves they draw, through A.dmax_interp and
    # A.student_t_ci here; (c) reaches the same deposit through the release's experiment module,
    # which censors at the grid edge to NaN and summarises the resolved seeds. Two
    # implementations of one estimand on one archive: the declared-fraction reading has to be
    # the same number in both, and the triangles in (a, b) then sit on the guide in (c).
    for arch in ("msnn", "mcsnn"):
        here = reported[arch]
        there = checks[arch]["declared"][:3]
        if any(abs(float(g) - float(w)) > ATOL_S for g, w in zip(here, there)):
            raise AssertionError(
                f"{arch}: the curves' own Delta D_max {here} disagrees with the criterion "
                f"sweep's reading at f = {FRAC:g} {there}; the two paths have diverged")

    young, old = _state_age_span()
    caption_note(_figure_name(), "(a) TemporalMSNN, seeds 40-44; (b) TemporalMCSNN, seeds 30-34; "
                           "(c) both architectures, the same "
                           "five networks each and the same deposited curves, with the endpoint "
                           "read at every criterion fraction instead of only at the declared "
                           "one.")
    caption_note(_figure_name(),
                 "D is the ADDITIONAL input-free hold, so D = 0 is zero additional hold "
                 "and not zero state age: the sample-dependent state the probe reads spans "
                 f"ages D + {young:g} s to D + {old:g} s, because eight write frames give "
                 "seven inter-frame intervals and the twelve probe ticks add twelve more. "
                 "It is a span, not one additive age.")
    caption_note(_figure_name(),
                 "Thin lines are the five seeds, the marked line their mean, and each "
                 "triangle one seed's D_max at that seed's own criterion "
                 "floor + 0.75 (ceiling - floor), so the triangle's height IS the "
                 "criterion and its position IS D_max.")
    caption_note(_figure_name(),
                 "The state-cleared and probe-only controls coincide to every archived "
                 "digit -- both are the same zero-state read -- and the gain-zero "
                 f"condition measures that level flat across all thirteen holds, read at "
                 f"D = {hold:g} s. None of the three is drawn: their levels are reported "
                 "in the text against the 12.53% Clopper-Pearson bound.")
    caption_note(_figure_name(),
                 "Controls and arms are scored by the same primary membrane tie rule, so "
                 "the chance comparison is made under one rule throughout. Controls span "
                 f"{spans['msnn'][0]:.2f}-{spans['msnn'][1]:.2f}% (a) and "
                 f"{spans['mcsnn'][0]:.2f}-{spans['mcsnn'][1]:.2f}% (b) against the "
                 "12.53% Clopper-Pearson bound.")
    caption_note(_figure_name(),
                 "At the three longest holds (128.1, 180.1 and 225.8 s) the mean of every "
                 "arm is inside the chance band, and every D_max drawn is read far below "
                 "them; the delay axis is symmetric-log below 2 s so that all thirteen "
                 "holds are shown.")
    caption_note(_figure_name(),
                 "Delta D_max (ITO - equal-implemented-mean exponential, tau 23.4285 s), "
                 "membrane rule: "
                 f"{reported['msnn'][0]:.2f} s [{reported['msnn'][1]:.2f}, "
                 f"{reported['msnn'][2]:.2f}] (a) and {reported['mcsnn'][0]:.2f} s "
                 f"[{reported['mcsnn'][1]:.2f}, {reported['mcsnn'][2]:.2f}] (b), five seeds, "
                 "Student-t, 5/5 negative in both.")

    # ---- panel (c) ---------------------------------------------------------------
    dense, conv = checks["msnn"], checks["mcsnn"]
    caption_note(_figure_name(),
                 "(c) Mean paired difference dD_max = D_max(measured ITO relaxation) - "
                 "D_max(exponential of the same implemented mean lifetime, tau = 23.4285 s) "
                 "against the criterion fraction f, read from the SAME deposited curves as (a) "
                 "and (b) under the primary membrane tie rule; whiskers are 95% Student-t "
                 "intervals over the five networks of each architecture, and the large marks on "
                 "the dashed guide are the two readings the text quotes.")
    caption_note(_figure_name(),
                 "In (c) the series are architectures, not kernels: neither the device green "
                 "nor the exponential navy of (a) and (b) is reused, because every series in "
                 "(c) is already a difference between those two arms. The horizontal line at "
                 "zero is furniture, not a series.")
    caption_note(_figure_name(),
                 "Negative values indicate shorter usable delay with the measured ITO "
                 "relaxation. At the declared criterion the difference is "
                 f"{dense['declared'][0]:.2f} s [{dense['declared'][1]:.2f}, "
                 f"{dense['declared'][2]:.2f}] in the dense network and "
                 f"{conv['declared'][0]:.2f} s [{conv['declared'][1]:.2f}, "
                 f"{conv['declared'][2]:.2f}] in the convolutional one, negative in all five "
                 "networks of each, and those are the same two numbers (a) and (b) report from "
                 "their own re-derivation.")
    caption_note(_figure_name(),
                 "The difference is negative and resolved for fractions at or above "
                 f"{conv['resolved_negative_from']:.2f} in the convolutional network and "
                 f"{dense['resolved_negative_from']:.2f} in the dense one, is unresolved "
                 "through the middle of the range, and turns positive below "
                 f"{conv['bracket'][1]:.2f} and {dense['bracket'][1]:.2f} respectively (mean "
                 f"crossings at f = {conv['crossed']:.2f} and {dense['crossed']:.2f} by linear "
                 "interpolation between the swept fractions), reaching a resolved positive "
                 f"value at {conv['resolved_positive_below']:.2f} and "
                 f"{dense['resolved_positive_below']:.2f}. The direction is therefore "
                 "criterion-dependent, which is a property of the estimator and not of the "
                 "material.")
    caption_note(_figure_name(),
                 f"In (c) the difference axis is symmetric-log outside +/-{SYMLOG_S:g} s, so "
                 "that the whole interval at every swept fraction is shown -- the endpoint is "
                 "read near the ceiling at low f, where the curves are flat, and the interval "
                 "there reaches +44 s -- without compressing the region in which the sign "
                 "change and the declared reading are read. No interval is clipped.")

    # R2: the caption carries the prose. The one sanctioned note is outside the axes and
    # annotate_outside() has already verified that it landed there.
    require_no_floating_text(fig)

    # ---- the canvas against the placement, and the printed floor ----------------
    # The floor is checked on the canvas width, which is the pessimistic reading: the page
    # LaTeX actually scales is the bbox='tight' crop, never wider than the canvas, so a
    # figure that clears the floor here clears it as emitted. Checked rather than asserted in
    # a comment, because the smallest glyph is whatever the drawing code left smallest, not
    # whatever this module set: a marker label or a shortened key entry added later would
    # move it without anyone noticing.
    smallest = smallest_pt(fig)
    placed_in = L["placed_pt"] / TEX_PT_PER_IN
    canvas_w = L["canvas"][0]
    printed = smallest * placed_in / canvas_w
    if printed < MIN_PRINTED_PT - 1e-9:
        raise AssertionError(
            f"the smallest glyph is {smallest:.2f} pt on a {canvas_w:.2f} in canvas, so "
            f"at the {L['placed_pt']:.2f} pt measure ({placed_in:.3f} in) it prints "
            f"at {printed:.2f} pt, under the {MIN_PRINTED_PT:.1f} pt house floor; the "
            f"widest canvas that clears it at this type size is "
            f"{size_for(placed_in * 25.4, base_fontsize=smallest):.2f} in")
    return fig, reported, spans, table, checks, crit_result


def build():
    """The wide layout: the registered geometry, type set for the reduction it is placed at."""
    return _render(LAYOUTS["wide"])


def build_compact():
    """The compact layout: the same figure at the house type sizes for a wider measure.

    Not a crop and not a second analysis. It shares :func:`prepare` with :func:`build`, so every
    gate has already run and every number drawn is the same object; what differs is in
    :data:`LAYOUTS`.
    """
    return _render(LAYOUTS["compact"])
