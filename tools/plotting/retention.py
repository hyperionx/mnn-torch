"""Retention figures: the measured relaxation, and the fading-state kernel derived from it.

Two producers, each taking no arguments and returning a ``Figure``, both reading
``data/device.npz``. ``physics_to_kernel`` is the derivation; ``device_to_primitive`` marks the
kernel identities that ``tools/quantities.py`` computes, and asserts the curve it draws is the one
those numbers describe.
"""
from __future__ import annotations
import json as _json
import numpy as _np
import pathlib as _pathlib
_DATA = _pathlib.Path(__file__).resolve().parents[2] / "data"

import json
import re

import numpy as np

from mnn_torch import estimators as A
from mnn_torch import archives as paths

__all__ = ["physics_to_kernel", "device_to_primitive", "device_to_primitive_compact"]





def _archive(name):
    return np.load(_DATA / f"{name}.npz", allow_pickle=False)


def _sidecar(name):
    return json.loads((_DATA / f"{name}.json").read_text())














def _kww(t, tau, beta):
    """``q(t) = exp[-(t/tau)^beta]`` -- the fitted shape, written once.

    Clipped away from zero only so that ``t = 0`` (the re-zeroed first sample) does
    not raise in the power; ``q(0) = 1`` either way.
    """
    t = np.asarray(t, float)
    return np.exp(-np.power(np.clip(t / float(tau), 1e-30, None), float(beta)))


def _mean_lifetime(tau, beta):
    """``<t> = (tau/beta) Gamma(1/beta)`` -- the mean lifetime of a KWW decay.

    This is the quantity the matched-exponential arm is matched ON, so it is written
    here as the identity rather than read as a number, and the registered constant is
    checked against it. ``gamma`` is imported here, the only place the module needs it.
    """
    from math import gamma
    return float(tau) / float(beta) * gamma(1.0 / float(beta))


def _kernel_identities():
    """The two kernel identities this figure marks, computed from the archives.

    One definition, because the arithmetic is easy to get subtly wrong and a figure must not mark
    a crossing the experiment does not agree with. The implemented mean is the first moment of the finite mode expansion (23.4285 s),
    not the analytic ``(tau/beta)Gamma(1/beta)`` (23.0323 s) that the trace property returns;
    and a crossover exists only against a named comparator, the implemented kernel meeting the
    analytic-mean arm at 40.963 s and the implemented-mean arm at 42.907 s.

    ``tools/quantities.py`` computes both, each named for its comparator, so the number this
    figure marks and the number a notebook quotes come from one calculation.
    """
    import quantities
    doc = quantities.values()
    need = ("kernel.implemented_mean", "kernel.analytic_mean",
            "kernel.crossover_vs_implemented_mean_s", "kernel.crossover_vs_implemented_mean_q",
            "kernel.crossover_vs_analytic_mean_s", "kernel.crossover_vs_analytic_mean_q")
    missing = [k for k in need if k not in doc]
    if missing:
        raise KeyError(f"{missing} is not computed; this panel marks the crossover and must not "
                       f"derive it a second time here")
    return {k.split(".", 1)[1]: doc[k] for k in need}


def _registered_comparator_tau():
    """The mean-matched exponential comparator ``tau`` the substitution arms were replayed under,
    read from the archive, or ``None`` if that record is not present.

    This exists so panel (b) can tie the exponential it draws to the exponential the
    experiment ran: the archived kernel key is a literal ``exp:<tau>``, and the figure
    asserts that the first moment of its own mode expansion reproduces it. ``None`` is returned
    rather than raised when no such record is present, which is the normal case: no shipped
    profile writes one. The figure then draws the same curve from its own modes and simply
    cannot cross-check it.
    """
    record = paths.output_dir(create=False) / "spiking_cohort.json"
    if not record.exists():
        return None
    meta = json.loads(record.read_text())["cohort_meta"]
    found = {float(key.split(":")[1])
             for row in meta.values() for key in (row.get("eval_kernels") or ())
             if str(key).startswith("exp:")}
    if len(found) != 1:
        raise AssertionError(
            f"expected exactly one exp:<tau> evaluation kernel in the archive, found "
            f"{sorted(found)}; panel (b) would not know which one it is drawing")
    return found.pop()


def _nine_reference_traces():
    """The nine reference transients, their registered fits, and the tie between them.

    Returns ``(traces, fits, sidecar_block)`` where ``traces`` is a list of nine
    ``(t, |I|)`` pairs in measurement order and ``fits`` the nine
    the registered per-trace fits, taken at the reference window.

    Why a tie is needed at all. The archive stores the measurement (flat samples with
    offsets) and the fitted parameters (a table of 54 rows over six truncation
    windows) as separate blocks, so a figure could easily draw one trace's samples
    under another trace's fit. The sidecar records that the two were reconciled on
    sample count and window edge after truncation for 9 of 9 traces; this recomputes
    that reconciliation from the raw samples and raises if it no longer holds. The
    reference window comes from the sidecar too, not from a constant here.
    """
    block = _sidecar("device")
    tie = block["reconciliation"]
    win_req = float(tie["window_req_s"])
    if tie["n_matching"] != tie["n_total"]:
        raise AssertionError(
            f"the archive's own trace/fit reconciliation is incomplete: "
            f"{tie['n_matching']} of {tie['n_total']} matched")

    # The registered per-trace fits, carried in the device archive under their own names. An
    # attempt to take them from the fit census instead failed here, correctly: four records run
    # past the reference window, so the census fitted 500 samples where the registered fit used
    # 494, and this figure's own sample-count assertion caught the substitution.
    with _archive("device") as z:
        off = z["ito_trace_offsets"]
        t_flat, i_flat = z["ito_trace_t_flat"], z["ito_trace_i_flat"]
        runs = z["ito_trace_run"]
        fits = {k: z[f"ito_registered_fit_{k}"]
                for k in ("run", "n", "window", "tau", "beta", "A", "floor")}
        table = {k: z[f"ito_registered_summary_{k}"]
                 for k in ("n", "tau", "beta", "meanlife")}

    if len(runs) != len(fits["run"]) or not np.array_equal(runs, fits["run"]):
        raise AssertionError(f"trace runs {list(runs)} are not the runs fitted at the "
                             f"{win_req:g} s reference window {list(fits['run'])}")

    traces = []
    for k in range(len(runs)):
        t = t_flat[off[k]:off[k + 1]]
        cur = np.abs(i_flat[off[k]:off[k + 1]])
        keep = t <= win_req                      # The truncation the fit was taken on
        if int(keep.sum()) != int(fits["n"][k]):
            raise AssertionError(
                f"Run {runs[k]}: {int(keep.sum())} samples inside {win_req:g} s but "
                f"the registered fit used {int(fits['n'][k])}")
        if not np.isclose(t[keep][-1], fits["window"][k], rtol=0, atol=1e-9):
            raise AssertionError(
                f"Run {runs[k]}: window edge {t[keep][-1]!r} != registered "
                f"{fits['window'][k]!r}")
        traces.append((t, cur, keep))

    # The summary row reported is the mean of these nine rows
    ml = np.array([_mean_lifetime(a, b) for a, b in zip(fits["tau"], fits["beta"])])
    # The nine fits' means must reproduce the registered summary of those same nine fits. An
    # attempt to check them against the rounded parameters quoted alongside instead failed
    # here: the summary has tau 16.0313 and mean lifetime 23.0584 where the quoted values are
    # 16.033 and 23.031. Both are correct for what they describe, and only one of them is what
    # this recomputation should equal.
    for name, mine, theirs in (("n", len(runs), int(table["n"][0])),
                               ("tau", fits["tau"].mean(), float(table["tau"][0])),
                               ("beta", fits["beta"].mean(), float(table["beta"][0])),
                               ("meanlife", ml.mean(), float(table["meanlife"][0]))):
        if not np.isclose(mine, theirs, rtol=1e-9, atol=0):
            raise AssertionError(
                f"figure recomputed the {win_req:g} s summary {name} as {mine!r} but "
                f"the archived table records {theirs!r}")
    return traces, fits, block


def physics_to_kernel():
    """A conceptual orientation figure: a fading state, a spread of barriers, a long tail.

    Fully conceptual, and deliberately so. This figure exists to let a reader who has
    never met a volatile synapse enter the argument. It makes three qualitative claims
    and nothing else:

      (a) each driven input row leaves one fading state, the programmed conductances set
          how strongly it reaches each column, and a column sum is what a classifier
          sees -- rows in, write, wait, probe, sums out;
      (b) a spread of energy barriers gives a spread of release rates;
      (c) a weighted sum of decay components produces a longer tail than one does.

    (a) shows the whole chain, because the quantity the task depends on is a column sum over many
    fading states, not one crosspoint. The array and its static electrical model are
    SiOx; only the decay shape is measured, on an ITO contact. The panel says so on
    its face, and the three fill levels are illustrative -- no cell is a fitted weight.

    No panel carries a number, and nothing here mixes a cartoon with an exact measured
    value. Computing (c) from the registered tau and beta and labelling it with the
    23.0 s mean lifetime, the nine-mode count and the 6x tail ratio, or putting the readout
    equation on (a), or drawing (b)'s traps at different heights between two electrodes,
    would together invite a literal reading of a picture that cannot support one -- in
    particular that distance from an electrode sets the release rate, which is false, and
    that the trap distribution shown is the identified one, which is not claimed
    anywhere. Every quantitative result now appears only in the later figures that
    measure it.

    So (b) is an energy-well cartoon with no geometry and no timescales, labelled fast
    and slow; and (c) is a generic distributed relaxation against a single exponential,
    on unnumbered axes. The classifier in (a) is an unlabelled box because the headline
    result is analogue -- spiking readout is a later test, not part of the orientation --
    and the stage is called "probe" rather than "read" because nothing leaves the array
    during the wait.

    ``figstyle.require_no_floating_text`` is deliberately not applied here. That check
    exists to push explanation off the data and into the caption, and it is right for
    every other figure in the release; in a cartoon the in-axes text is the encoding.

    Returns the ``Figure``; canonical output name ``fig0_physics.png``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    from .common import apply_style
    apply_style()

    ink, teal, blue = "#2b2b2b", "#3aa07a", "#2f4b8f"
    grey, amber = "#9aa6b2", "#c9821f"

    fig = plt.figure(figsize=(11.6, 4.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 0.94, 1.02], wspace=0.26,
                          left=0.025, right=0.975, top=0.84, bottom=0.13)

    # ---- (a) the whole chain: rows -> fading crosspoints -> wait -> probe ---
    # -----------  -> summed column currents -> classifier -------------------
    # Why the whole chain and not one cell. A single crosspoint being written, waited on and
    # read is true but incomplete: it never shows how a fading cell state reaches a decision,
    # so a reader cannot see that the quantity the task depends on is a column sum of many
    # fading states rather than one cell's current. The array is also named here, because
    # "a volatile crosspoint" leaves the composition implicit: the crossbar and its static
    # SiOx, and only the decay shape is measured, on an ITO-contacted device.
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a)  fading states, summed per column",
                 fontsize=10.0, loc="left", pad=6)
    # No provenance line on the canvas. It read "simulated SiOx crossbar; the decay shape
    # alone is measured, on an ITO contact" and was the widest text in the panel, so it
    # set (a)'s width and took room from (b). Both captions state it, so it is not lost.

    ROWS = (8.68, 7.70, 6.72)
    COLS = (2.60, 4.00, 5.40)
    # The fading state is per row, not per crosspoint. Nine crosspoints at three fill levels
    # would say each cell holds its own decaying state, and the implementation does not:
    # VolatileSynapse.init_state is
    # (batch, n_rows, k), one relaxation per input row, and its own equation is
    # I_ij(t) = I_static(V_i, G_ij) + A(V_i, G_ij) q_i(t) -- q indexed by the row, with
    # the crosspoint entering only through its programmed conductance. So the row lines
    # carry the state here, at three levels, and the crosspoints carry conductance, at
    # three sizes.
    state = (0.95, 0.42, 0.68)
    for y, lvl in zip(ROWS, state):
        ax.plot([1.75, 6.20], [y, y], color=teal, lw=2.4, alpha=lvl, zorder=2,
                solid_capstyle="round")
        ax.annotate("", xy=(1.80, y), xytext=(1.05, y),
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.1))
    for x in COLS:
        ax.plot([x, x], [6.00, 9.20], color=grey, lw=1.4, zorder=1)
    # Rotated, at the far left: laid horizontally above the top arrow it collided with
    # the provenance line, which has to span the panel width
    ax.text(0.52, 7.70, "input rows", fontsize=8.2, color=ink, rotation=90,
            ha="center", va="center")
    ax.text(6.42, 8.68, "each row leaves\na fading state", fontsize=8.0, color=teal,
            ha="left", va="center", linespacing=1.25)

    # The crosspoints are conductances, drawn at three sizes. They do not fade; they set
    # how strongly a row's state reaches each column.
    gsz = ((0.34, 0.20, 0.28), (0.22, 0.32, 0.16), (0.30, 0.15, 0.35))
    for j, y in enumerate(ROWS):
        for i, x in enumerate(COLS):
            ax.add_patch(Circle((x, y), gsz[j][i], fc="white", ec=ink, lw=1.2,
                                zorder=4))
    ax.annotate("programmed\nconductances", xy=(5.40 + 0.30, 6.72),
                xytext=(6.42, 6.60), fontsize=8.0, color=ink, ha="left", va="center",
                linespacing=1.25,
                arrowprops=dict(arrowstyle="-", color=grey, lw=0.8,
                                shrinkA=1.0, shrinkB=2.0))

    # Each column carries the sum of the currents through its own cells.
    for x in COLS:
        ax.annotate("", xy=(x, 5.30), xytext=(x, 6.02),
                    arrowprops=dict(arrowstyle="-|>", color=grey, lw=1.2))
        ax.text(x, 5.00, r"$\Sigma$", fontsize=11.5, color=ink, ha="center",
                va="center", zorder=4)
    ax.text(4.00, 4.22, "summed column currents", fontsize=8.2, color=ink,
            ha="center", va="center")
    ax.add_patch(Rectangle((7.05, 4.42), 2.55, 1.15, fc="#eef1f4", ec=ink, lw=0.9,
                           zorder=3))
    ax.text(8.32, 5.00, "classifier", fontsize=8.8, color=ink, ha="center",
            va="center", zorder=4)
    ax.annotate("", xy=(6.99, 5.00), xytext=(5.90, 5.00),
                arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.2))

    # The state against time, with the three stages named on it. "probe" rather than
    # "read": nothing is being read out of the array during the wait, and the column sum
    # above is what the probe forms.
    t = np.linspace(0.0, 10.0, 400)
    y = np.where(t < 1.6, 0.0, np.exp(-np.power(np.clip((t - 1.6) / 3.4, 0, None), 0.6)))
    ax.plot(1.2 + 0.76 * t, 1.05 + 2.05 * y, color=teal, lw=2.2, zorder=3,
            solid_capstyle="round")
    ax.annotate("", xy=(1.2, 1.05), xytext=(1.2, 3.35),
                arrowprops=dict(arrowstyle="<-", color=ink, lw=1.0))
    ax.plot([1.2, 9.3], [1.05, 1.05], color=ink, lw=1.0)
    ax.text(0.72, 2.2, "state", fontsize=8.4, color=ink, rotation=90,
            va="center", ha="center")
    ax.text(9.30, 0.66, "time", fontsize=8.4, color=grey, ha="right", va="top",
            style="italic")
    # The write tick sits on the rise (x = 1.2 + 0.76*1.6 = 2.42), so the sharp step in
    # the trace is the write event.
    for x, lab, col in ((2.42, "write", amber), (4.9, "wait", ink),
                        (7.25, "probe", ink)):
        ax.plot([x, x], [1.05, 1.30], color=col, lw=1.0)
        ax.text(x, 0.66, lab, fontsize=8.3, color=col, ha="center", va="top")
    ax.text(6.55, 2.85, "no input arrives, yet\nthe states keep fading",
            fontsize=8.2, color=teal, ha="center", va="center", linespacing=1.3)

    # ---- (b) a spread of barriers gives a spread of release rates ----------
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(b)  a spread of barriers, a spread of rates",
                 fontsize=10.0, loc="left", pad=6)
    ax.annotate("", xy=(1.15, 8.9), xytext=(1.15, 1.7),
                arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.1))
    ax.text(0.66, 5.3, "energy", fontsize=8.8, color=ink, rotation=90,
            va="center", ha="center")

    # Two wells of different depth. Depth is the only encoded quantity: the wells sit
    # side by side for legibility and their separation means nothing.
    def well(x0, depth, label, colour, note):
        u = np.linspace(-1.0, 1.0, 200)
        floor = 7.45 - depth
        ax.plot(x0 + 1.35 * u, floor + depth * u ** 2, color=colour, lw=2.2,
                zorder=2, solid_capstyle="round")
        ax.add_patch(Circle((x0, floor + 0.17), 0.17, fc=colour, ec="white", lw=0.8,
                            zorder=4))
        ax.add_patch(FancyArrowPatch((x0, floor + 0.42), (x0, 7.62),
                                     arrowstyle="-|>", mutation_scale=11,
                                     color=colour, lw=1.7, zorder=3))
        ax.text(x0, floor - 0.62, label, fontsize=8.6, color=colour, ha="center",
                va="top")
        ax.text(x0, floor - 1.32, note, fontsize=8.1, color=ink, ha="center",
                va="top")

    ax.plot([2.0, 9.3], [7.62, 7.62], color=ink, lw=1.2, zorder=2)
    ax.text(9.25, 7.85, "released", fontsize=8.4, color=ink, ha="right", va="bottom")
    well(3.35, 1.5, "shallow barrier", teal, "releases fast")
    well(7.35, 4.3, "deep barrier", "#2d6b52", "releases slowly")
    ax.text(5.0, 0.42, "the depth of the barrier sets the rate,\n"
                       "so a range of depths gives a range of rates",
            fontsize=8.4, color=ink, ha="center", va="center", linespacing=1.4)

    # ---- (c) a weighted sum of components gives a long tail ----------------
    ax = fig.add_subplot(gs[0, 2])
    ax.set_title("(c)  a weighted sum of components gives a long tail",
                 fontsize=10.0, loc="left", pad=6)
    # Illustrative only. Round numbers in arbitrary units, chosen so the crossing and
    # the tail are legible; they are not the fitted parameters and the axes carry no
    # ticks, so nothing here can be read off as a result.
    t = np.linspace(0.0, 6.0, 700)
    distributed = np.exp(-np.power(np.clip(t, 1e-30, None), 0.5))
    single = np.exp(-t)
    ax.plot(t, distributed, color=teal, lw=2.7, zorder=4, label="weighted sum")
    ax.plot(t, single, color=amber, lw=2.3, ls="--", zorder=3, label="single component")
    ax.fill_between(t, single, distributed, where=distributed > single,
                    color=teal, alpha=0.13, lw=0, zorder=2)
    ax.annotate("the tail the weighted\nsum still holds",
                xy=(4.3, float(np.exp(-np.sqrt(4.3))) + 0.03), xytext=(3.05, 0.42),
                fontsize=8.4, color=ink, ha="center", linespacing=1.35,
                arrowprops=dict(arrowstyle="-|>", color=grey, lw=1.0,
                                connectionstyle="arc3,rad=0.18"))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("time since the input arrived")
    ax.set_ylabel("state still held")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8.6, loc="upper right", handlelength=1.7,
              borderaxespad=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # The panel must stay a cartoon: if anyone reattaches measured parameters here,
    # this is the check that should stop them.
    assert not ax.get_xticks().size and not ax.get_yticks().size, (
        "panel (c) is conceptual and must carry no numeric ticks")
    return fig



#: Canvas per variant, in inches: ``panels -> (width, height)``.
#:
#: Three panels keep the registered geometry, 10.4 x 3.3 in. It is what the registered copy was
#: emitted at and the default must not move.
#:
#: Two panels are re-fitted, not cropped. Dropping (c) frees a third of the measure, so the
#: remaining two panels are re-sized for the placement they actually get rather than left at
#: two thirds of a three-panel row: the compact layout is placed at full width in a
#: 510.0 pt text block, i.e. 510/72.27 = 7.057 in, and ``savefig(bbox_inches='tight')`` trims
#: about 0.20 in of margin, so a 7.38 in canvas emits a 7.177 in page and arrives at 0.983x --
#: the 7.4 pt tick and legend glyphs, which are the smallest on the canvas once (c)'s 7.2 pt
#: key is gone, print at 7.28 pt and clear the 7 pt house floor by 4%. The widest canvas that
#: would still clear it here is 7.46 in (:func:`~.common.size_for`), so the 7.38 in choice is
#: inside the bound rather than at it, and the floor would not bind until the float were placed
#: below 0.962\textwidth.
#:
#: Height is the free lever and is spent, not saved. LaTeX scales a figure by its width, so a
#: taller canvas costs nothing in printed type while the axes grow, which is the ratio the eye
#: judges (:func:`~.common.axes_height_for`). At 3.20 in the axes come out 2.45 in tall, so one
#: em of the 7.8 pt label type is 4.4% of the axes height against the 4.6% house target; the
#: 2.72-3.05 in canvases tried first sat at 4.8% and read text-heavy.
#:
#: The emitted widths above are quoted to a thousandth of an inch and the tight bbox is settled
#: by the text metrics, so they move by ~0.01 in between Matplotlib releases (3.11.0 as emitted,
#: 3.10.9 in the release's own ``.venv``). That is two hundredths of a printed point and does
#: not approach the floor; do not chase it by re-tuning the canvas.
_CANVAS = {3: (10.4, 3.3), 2: (7.38, 3.20)}


def device_to_primitive(dataset="nmnist", *, panels=3):
    # The crossings are not drawn and not captioned here. The twelve-mode kernel meets the
    # exponential of its own implemented mean at 42.9 s (q = 0.1602) and the exponential of
    # the analytic mean at 41.0 s (q = 0.1689); ``tools/quantities.py`` computes both
    # under crossover_vs_*_q, and the reported one is quoted in the Results text.
    """The measured ITO relaxation, the shape fitted to it, and the kernel it becomes.

    The argument in three panels.

    (a) the nine near-zero-bias transients, as measured, each under its own registered
        KWW fit. They are within-session repeats -- one pad, one session, one protocol,
        taken back to back -- so they are coloured by measurement order, which is also
        the order in which the fitted amplitude drifts, and that factor is stated in the
        key. They are not nine independent validations of the fit and their spread is
        not offered as evidence that the fit reproduces.
    (b) the same nine collapsed onto ``q = (|I| - I_0)/A``, against the registered
        stretched exponential and against the single exponential matched on mean
        lifetime. The gap between those two curves is the whole claim: a stretched
        decay is not a leak with a different time constant, and matching the mean
        lifetime does not match the shape.

        Both readings OF "matched on mean lifetime" are drawn, because they are not the
        same exponential and the reported comparison uses the first: the mean of the
        Twelve modes the simulation integrates (23.4285 s, the archived ``exp:<tau>``
        evaluation kernel) and the analytic ``(tau/beta)Gamma(1/beta)`` of the fitted KWW
        (23.0323 s). They differ by 1.7% and are all but coincident here, which is why
        the crossover is the thing marked rather than the separation.

        The marked points are where the implemented kernel crosses each exponential, and
        they are properties of the twelve-mode curve, not of the analytic KWW drawn beside
        it: the kernel crosses the analytic-mean exponential at 40.96 s while the closed
        form crosses the same comparator at 41.86 s. Beyond a crossover the measured
        relaxation holds more than the equal-mean leak; before it, less. Both marks come
        from :func:`~tools.profile_matched.kernel_crossover` on this panel's own modes.
    (c) what the network actually runs. The kernel is ``k`` positive exponential modes
        fitted to that shape by :func:`mnn_torch.transient.kohlrausch_modes`, at the
        registered ``k_modes`` and ``span_decades``; the stems are the mode weights and
        the reconstruction is drawn over the exact shape in (b), where it is
        deliberately hard to tell apart. The longest mode sits at the measurement
        window edge, which is marked, because a mode beyond the window is unconstrained
        by the measurement -- the caveat that set these span bounds.

    What is asserted. The nine sample blocks are re-tied to the nine registered fits on
    sample count and window edge; the archived summary row for the reference window is
    re-derived as the mean of those nine; and the registered reference constants
    (``tau_kww``, ``beta``, ``mean_lifetime``) are checked against the nine-trace means
    and against the mean-lifetime identity. A panel that drew the measurement under
    parameters it disagrees with would look like evidence, so it raises instead. The mode
    expansion is built at the nnls span the benchmark used -- ``tmax_tau`` widened to cover
    the registered delay grid, not :func:`~mnn_torch.transient.kohlrausch_modes`'s rounded
    default -- and its first moment is checked against the archived comparator ``tau``, so
    the kernel this figure plots is the kernel the reported runs integrated.

    Two consumers, one producer: ``panels``. The default 3 is the figure described above and
    is what the registry and the verify pass get; nothing about it
    moves. ``panels=2`` emits (a) and (b) alone, for a document that does not discuss the mode
    decomposition. The reason is not space: the stems are a numerical approximation -- twelve
    positive exponentials fitted to one measured shape by nnls -- and drawn as a spectrum with
    a weight axis they read as twelve identified physical release channels, which is a claim
    neither the measurement nor the fit supports. A document that has already shown a spread
    of rates conceptually is better served by dropping them than by captioning the difference.

    What the two-panel variant keeps. (b) still draws all four of its objects, the numerical
    kernel included: the kernel is what the network integrates, so removing the curve would
    remove the thing the panel exists to tie the measurement to. What goes is the decomposition
    -- the per-mode weights -- and with it the mode count, which is the implementation detail
    the panel-(c) reading turns into physics. Its key therefore says ``numerical kernel`` and
    not ``12-mode kernel (c)``: the back-reference would point at a panel that is not there,
    and the count would reintroduce exactly what was removed.

    Every gate runs in both variants: the mode partition, the negative-weight refusal, the
    fitted-tau-is-a-mode identity, the in-window excess and both crossovers are computed
    unconditionally, and only the drawing of (c) is conditional. A figure that stopped checking a
    quantity because it stopped showing it would be weaker, not simpler.

    This reads the archive, not the nine ``.xls`` files behind it;
    the numbers are the deposited ones and no fit is re-run here.
    """
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    from .common import (PALETTE, SMALL_FONTSIZE, annotate_outside, apply_style, house_grid,
                           legend_overlaps_data, panel, require_no_floating_text,
                           require_plain_tick_labels)
    from mnn_torch.volatile import KohlrauschTrace
    apply_style()

    if panels not in _CANVAS:
        raise ValueError(f"panels={panels!r}: this figure is drawn as 3 (the registered "
                         f"figure) or 2 ((a) and (b) alone, mode weights dropped)")

    ident = _kernel_identities()
    traces, fits, block = _nine_reference_traces()
    dev = _sidecar("device")
    tau_ref, beta_ref = float(dev["kernel"]["tau_kww"]), float(dev["kernel"]["beta"])
    ml_ref = float(dev["kernel"]["mean_lifetime"])
    n_modes = int(dev["kernel_construction"]["k_modes"])
    span = tuple(dev["kernel_construction"]["span_decades"])

    # The registered constants must be the constants these nine traces support
    if not np.isclose(fits["tau"].mean(), tau_ref, rtol=5e-3, atol=0):
        raise AssertionError(f"the nine traces mean tau = {fits['tau'].mean():.4f} s "
                             f"but the record is registered at {tau_ref} s")
    if not np.isclose(fits["beta"].mean(), beta_ref, rtol=5e-3, atol=0):
        raise AssertionError(f"the nine traces mean beta = {fits['beta'].mean():.4f} "
                             f"but the record is registered at {beta_ref}")
    if abs(_mean_lifetime(tau_ref, beta_ref) - ml_ref) > 1e-2:
        raise AssertionError(
            f"(tau/beta)Gamma(1/beta) = {_mean_lifetime(tau_ref, beta_ref):.4f} s at "
            f"the registered tau/beta, but the record registers a mean lifetime "
            f"of {ml_ref} s")

    # The kernel the reported runs integrated, not the rounded default. `netbench`
    # widens the nnls target grid to cover the registered delay grid
    # (`tmax_tau_for`: 1.5 * max delay / tau, floored at 8), and the mode weights --
    # Hence the implemented mean lifetime and both crossovers -- depend on it: at the
    # default `tmax_tau=21.0` the first moment comes out 23.4316 s instead of 23.4285 s,
    # which is the number the archived comparator arm is named after. Derived from the
    # sidecar's own delay grid so a re-registration cannot leave this behind.
    # The grid end is the archive's, not recomputed here: it is 1.5 * window / tau, and the
    # quantities that describe this kernel are computed with exactly that value
    tmax_tau = float(dev["kernel_construction"]["tmax_tau"])
    trace = KohlrauschTrace(tau_ref, beta_ref, k=n_modes, dt=float(dev["kernel_construction"]["dt_stim_s"]),
                            span_decades=span, tmax_tau=tmax_tau)
    # ml_impl: first moment of the modes (what the simulation decays with).
    # ml_exact: (tau/beta)Gamma(1/beta) of the fitted shape, i.e. the value the
    # `exp_meanlife` arm was built from -- the sidecar's 23.031 is that number rounded,
    # and it is checked against the identity above rather than used to draw a curve.
    ml_impl = ident["implemented_mean"]
    ml_exact = _mean_lifetime(tau_ref, beta_ref)
    t_x_impl = ident["crossover_vs_implemented_mean_s"]
    q_x_impl = ident["crossover_vs_implemented_mean_q"]
    t_x_exact = ident["crossover_vs_analytic_mean_s"]
    q_x_exact = ident["crossover_vs_analytic_mean_q"]
    # The quantities come from the reference modes; this panel draws its own, so tie them
    own = float((_np.asarray(trace.weights, float) * _np.asarray(trace.mode_taus, float)).sum()
                / _np.asarray(trace.weights, float).sum())
    if not _np.isclose(own, ml_impl, rtol=1e-4, atol=0):
        raise AssertionError(
            f"this panel's modes have a first moment of {own:.4f} s but the computed value is "
            f"{ml_impl:.4f} s: the curve drawn is not the one that describes")

    registered_tau = _registered_comparator_tau()
    if registered_tau is not None and not np.isclose(ml_impl, registered_tau,
                                                     rtol=1e-4, atol=0):
        raise AssertionError(
            f"these modes have a first moment of {ml_impl:.4f} s, but the archive "
            f"replayed its exponential comparator at {registered_tau} s: the curve this "
            f"panel would draw is not the one the experiment ran")
    if not (np.isfinite(t_x_impl) and np.isfinite(t_x_exact)):
        raise AssertionError(
            f"the implemented kernel does not cross its equal-mean exponentials inside "
            f"the search horizon ({t_x_exact}, {t_x_impl}); there would be nothing to mark")
    if not t_x_exact < t_x_impl:
        raise AssertionError(
            f"the crossover against the shorter comparator ({ml_exact:.4f} s) must come "
            f"first, but got {t_x_exact:.3f} s against {t_x_impl:.3f} s")

    win = float(block["reconciliation"]["window_req_s"])
    fig, axes = plt.subplots(1, panels, figsize=_CANVAS[panels])
    ax_a, ax_b = axes[0], axes[1]
    ax_c = axes[2] if panels == 3 else None

    # --- (a) the measurement ------------------------------------------------
    # One grey for every repeat, not A dark-to-light ramp in acquisition order. That ramp
    # asserts a monotonic drift, and the fitted amplitudes are not monotonic: over runs
    # 545-555 they go 2.02, 2.49, 2.68, 2.58, 2.84, 3.38, 3.28, 3.68, 3.78 pA, reversing
    # Twice. Their span is a statistic for the caption. Grey for the repeats and green for
    # the fits, which is what (b) uses for the same two things, so one mapping carries
    # across the row.
    # Dashed for the repeats, solid for the fits: the fit is the continuous object the rest
    # of the row carries forward, and at 500 samples over 226 s a dashed measured trace still
    # reads as a trace while letting the solid fit through it.
    tgrid = np.linspace(0.0, win, 600)
    for t, cur, keep in traces:
        ax_a.plot(t[keep], cur[keep] * 1e12, lw=0.7, ls=(0, (2.6, 2.2)),
                  color=PALETTE["control"], alpha=0.85)
    for k in range(len(traces)):
        pred = (fits["floor"][k] + fits["A"][k]
                * _kww(tgrid, fits["tau"][k], fits["beta"][k])) * 1e12
        ax_a.plot(tgrid, pred, lw=1.0, color=PALETTE["device"], alpha=0.9, zorder=5)
    ax_a.set_xlabel("time after bias removal, $t$ (s)")
    ax_a.set_ylabel(r"current, $|I|$ (pA)")
    ax_a.set_xlim(0, win * 1.01)
    ax_a.legend(handles=[Line2D([], [], color=PALETTE["control"], lw=1.2,
                                ls=(0, (2.6, 2.2))),
                         Line2D([], [], color=PALETTE["device"], lw=1.5)],
                labels=["measured", "fitted"],
                frameon=False, fontsize=7.4, loc="center right")
    house_grid(ax_a)

    # --- (b) the collapse, and the two candidate shapes ---------------------
    q_all, t_pos = [], []
    for k, (t, cur, keep) in enumerate(traces):
        q = (cur[keep] - fits["floor"][k]) / fits["A"][k]
        pos = t[keep] > 0                        # t was re-zeroed; log axis drops it
        q_all.append(q[pos])
        t_pos.append(t[keep][pos])
        ax_b.plot(t[keep][pos], q[pos], lw=0.6, color=PALETTE["control"], alpha=0.8,
                  zorder=2,
                  label="normalised repeats" if k == 0 else None)
    q_all = np.concatenate(q_all)
    t_lo = min(float(t.min()) for t in t_pos)
    tlog = np.logspace(np.log10(t_lo * 0.7), np.log10(win * 1.15), 600)
    taus, weights = trace.mode_taus, trace.weights
    if np.any(weights < 0):
        raise AssertionError("kernel modes came back with a negative weight; the "
                             "trace could grow of its own accord")
    if not np.isclose(taus[int(np.argmin(np.abs(taus - tau_ref)))], tau_ref):
        raise AssertionError(f"the fitted tau {tau_ref} s is not one of the kernel's "
                             f"modes {list(taus)}")
    # Normalised by the mode sum, because that is what `KohlrauschTrace.step` divides by:
    # The raw nnls weights sum to 0.985, so an unnormalised curve would sit 1.5% below the
    # kernel the network reads and would report an in-window excess of 1.004x where the
    # registered value is 1.019x.
    kernel = (np.exp(-tlog[:, None] / taus[None, :]) * weights).sum(1) / trace.norm
    exact = _kww(tlog, tau_ref, beta_ref)
    # The in-window excess is now a gate, not a label. It was printed in the key, which put
    # a four-figure number on the canvas for a quantity a reader cannot act on; what it is
    # worth keeping for is catching an unnormalised weight sum, which would sit 1.5% low
    # and report 1.004x where the registered kernel gives 1.019x.
    excess = float((kernel / exact)[tlog <= win].max())
    if not 1.0 <= excess < 1.05:
        raise AssertionError(
            f"the {n_modes}-mode kernel exceeds the fitted shape by {excess:.4f}x inside "
            f"the window; a normalised kernel stays within a few percent, so the weights "
            f"or the normalisation are not the ones the network reads")
    ax_b.plot(tlog, exact, lw=2.0, color=PALETTE["device"], zorder=6,
              label="KWW fit")
    # The key names the curve only when the figure can support the name. With (c) drawn, the
    # label carries the mode count and points at the panel that shows the weights, so a reader
    # can check the count. With (c) dropped, the curve is drawn but not named: the back-reference
    # would point at a panel that is not there, and any name for it -- mode count or not -- puts
    # an implementation term in a key whose figure withholds the implementation. The curve still
    # shows that the integrated approximation follows the fit, which is what (b) is for.
    # And with (c) dropped the curve goes too, not merely its label. Unlabelled it is an
    # unexplained dotted line; labelled it names the implementation this variant withholds. What
    # it evidences -- that the integrated approximation follows the fit -- is asserted by the
    # in-window excess gate above and stated in the Methods, so nothing rests on drawing it.
    if panels == 3:
        ax_b.plot(tlog, kernel, lw=1.1, ls=(0, (1.4, 1.6)), color=PALETTE["ink"], zorder=7,
                  label=rf"{n_modes}-mode kernel (c)")
    # The comparator the reported substitution used (blue), and the analytic-mean reading
    # of the same match (grey, the sensitivity). They differ by 1.7% in tau, which is less
    # than a line width everywhere on this axis -- the grey shows through the blue dashes
    # and nowhere else -- so the pair is drawn for what it moves, which is the crossover
    # below, and not for a separation a reader could measure here.
    # One exponential, the comparator the substitution actually replayed (equal implemented
    # mode mean). The analytic-mean reading of the same match was drawn beside it in grey,
    # and the two differ by 1.7% in tau, which is less than a line width everywhere on this
    # axis: the grey only ever showed through the blue dashes, so the pair read as one
    # smudged curve with two keys. The sensitivity is reported in the text.
    ax_b.plot(tlog, np.exp(-tlog / ml_impl), lw=1.7, ls=(0, (4.0, 2.0)),
              color=PALETTE["exponential"], zorder=5, label="exponential")
    # ONE crossover mark, not two, and no key entry. The earlier objection recorded here was to
    # drawing both crossings as a ring, a dot and a dropline 2 s apart out of 43, which needed a
    # key of its own to say which curve each mark belonged to. The Results now turn on where the
    # two profiles are equal -- before it the exponential retains more state, after it the measured
    # profile does -- so the one crossing the replay used is named on the axis, as a dropline with
    # its time written beside it. That needs no key.
    #
    # WHICH crossing, because two exist and they are not interchangeable. This is the implemented
    # twelve-mode kernel meeting the exponential of its own implemented mean, at 42.907 s, which is
    # the number the Results quote. The closed-form KWW drawn in this panel meets the same
    # exponential 0.9 s later, at 43.79 s: 0.009 decades, less than a point on this axis, so the
    # mark sits on the visible intersection either way. The kernel crossing is the one marked
    # because it is the one the replayed comparison produced.
    # The words go outside the axes, not over the data: the house rule is that explanatory text
    # belongs in the caption, and annotate_outside is the one sanctioned on-canvas note. So the
    # dropline marks the place and the note beneath the panel names it.
    # Bounded, not a full-height axvline: at full height the dropline reached the key and the
    # legend-over-ink gate refused the figure. It only has to reach the crossing it marks.
    #
    # At full ink and a coarser dash, because the first attempt drew it at alpha 0.55 and lw 0.7,
    # which is what the house grid is drawn at: on the page it read as one more gridline and the
    # mark was invisible. The open dot on the intersection is what ties the line to the two curves;
    # one dot for one crossing needs no key.
    ax_b.vlines(t_x_impl, -0.02, 0.50, lw=1.0, ls=(0, (3.2, 2.0)),
                color=PALETTE["ink"], alpha=1.0, zorder=8)
    ax_b.plot([t_x_impl], [q_x_impl], marker="o", ms=3.4, mfc="white",
              mec=PALETTE["ink"], mew=1.0, ls="none", zorder=9)
    annotate_outside(ax_b, f"dashed vertical: profiles equal at {t_x_impl:.1f} s",
                     where="below right")
    ax_b.set_xscale("log")
    ax_b.set_xlim(tlog[0], win * 1.2)
    # Limits from the data, so that no normalised sample is hidden off-axis: the tail
    # is noise about zero and a few samples of the nine sit below it. The headroom is
    # 1.50 rather than 1.40 because the curve key is now five entries deep (see below).
    ax_b.set_ylim(min(-0.04, float(q_all.min()) - 0.02), 1.50)
    if not (q_all.max() < ax_b.get_ylim()[1] and q_all.min() >= ax_b.get_ylim()[0]):
        raise AssertionError(f"normalised samples span {q_all.min():.3f} to "
                             f"{q_all.max():.3f}, outside the drawn "
                             f"{ax_b.get_ylim()}")
    ax_b.set_xlabel("time after bias removal, $t$ (s)")
    ax_b.set_ylabel(r"normalised trace, $q = (|I| - I_0)/A$")
    # The key sits in headroom above every curve rather than in a corner. Inside the
    # data box it has nowhere to go: the collapse fills the diagonal, the tail fills the
    # bottom right and a four-entry key is half the panel wide, so the checked
    # placements all cross ink. The top of the axis is opened past 1 to hold it, which
    # costs a band of white and hides nothing.
    legend = ax_b.legend(frameon=False, fontsize=SMALL_FONTSIZE, loc="upper right",
                         handlelength=1.9, labelspacing=0.42, borderaxespad=0.25)
    ax_b.add_artist(legend)
    house_grid(ax_b)

    # --- (c) the kernel the network runs ------------------------------------
    # The partition is computed in both variants, deliberately, and is simply drawn nowhere
    # when (c) is dropped. Nothing else needs adding here: the two identities this panel used
    # to carry visually -- no negative weight, and the fitted tau is one of the modes -- were
    # already moved up into the (b) block, which runs in both variants, so dropping (c) drops
    # a drawing and no check. The line stays unconditional so that the weighted/zero partition
    # is still derived on every run and a variant cannot diverge in what it computes.
    live = weights > 0
    if ax_c is not None:
        ax_c.vlines(taus[live], 0, weights[live], color=PALETTE["device"], lw=1.6,
                    zorder=3)
        ax_c.plot(taus[live], weights[live], "o", ms=4.2, color=PALETTE["device"],
                  zorder=4, label="weighted mode")
        ax_c.plot(taus[~live], np.zeros((~live).sum()), "x", ms=4.6, mew=1.0,
                  color=PALETTE["control"], zorder=4, label="zero-weight mode")
        # Both markers go in the key, not on the canvas: at this width a label beside the
        # window line lands on the tallest stem, which is the mode it is labelling.
        # The fitted-tau rule is gone. It fell at 16.03 s, within a line width of the mode
        # stem the fit selects, so the dotted rule was hidden behind that stem at every width
        # tried and the key promised a line a reader could not find. The identity it stood for
        # -- the fitted tau is one of the modes -- is asserted above instead, where a failure
        # stops the figure rather than needing to be seen.
        ax_c.axvline(win, ymax=0.58, color=PALETTE["reference"], lw=0.9, ls="--", zorder=2,
                     label="observation window")
        ax_c.set_xscale("log")
        ax_c.set_xlim(taus.min() * 0.55, max(taus.max(), win) * 2.2)
        ax_c.set_ylim(0, float(weights.max()) * 1.55)
        ax_c.set_xlabel(r"mode time constant, $\tau_i$ (s)")
        ax_c.set_ylabel("mode weight, $w_i$")

        ax_c.legend(frameon=False, fontsize=7.2, loc="upper left")
        house_grid(ax_c)

    for ax, letter in zip(axes, "abc"):
        panel(ax, letter)
    fig.tight_layout()
    require_no_floating_text(fig)   # Every statistic here is in a key or the caption
    # The axes are axes. Nothing here writes a categorical tick label, so this is a standing
    # check rather than a fix: it refuses a later edit that moves a statistic or a series
    # colour onto a tick, which is the one way a figure passing the floating-text rule can
    # still carry a smuggled key.
    for ax in axes:
        require_plain_tick_labels(ax)
    # (b) carries one key, in the headroom above the curves, and its placement may not be
    # taken on trust: a reworded label grows it into the collapse it sits over. It is checked
    # in both variants, and the two-panel variant is the one that needs it: (b) is wider
    # there, the key's label set changed, and the collapse it sits over did not move.
    if legend_overlaps_data(ax_b, legend):
        raise AssertionError(
            f"panel (b)'s key covers plotted ink; shorten a label, or open more headroom "
            f"than the {ax_b.get_ylim()[1]} the ylim allows")
    return fig


def device_to_primitive_compact(dataset="nmnist"):
    """The two-panel layout of :func:`device_to_primitive`: the measured relaxation and the
    shape fitted to it, without the mode decomposition.

    One producer, two layouts. This is a registered wrapper, not a second drawing: it calls the
    same function with ``panels=2``, whose canvas is re-fitted rather than cropped (see
    ``_CANVAS``). Anything the two layouts share -- the fit, the traces, the kernel -- can
    therefore never disagree between them, because there is only one of it.
    """
    return device_to_primitive(dataset, panels=2)
