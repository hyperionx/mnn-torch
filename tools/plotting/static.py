"""Static figures: the measured device, the network diagrams, and the training histories.

Each producer takes no arguments and returns a ``Figure``. The device arrays and the training
histories live in separate archives, so a producer names the one it wants.

``snn_schematic`` and ``msnn_architecture`` are drawn from constants -- they encode no
measurement. The rest read ``data/device.npz`` or ``data/static.npz``.
"""
from __future__ import annotations
import json as _json
import pathlib as _pathlib

import numpy as _np


def _archive(name):
    """Path to one rebuilt archive, resolved beside this tree rather than by search."""
    return _pathlib.Path(__file__).resolve().parents[2] / "data" / f"{name}.npz"


def _sidecar(name):
    return _json.loads((_archive(name).with_suffix(".json")).read_text())


"""Static-side figures: device schematics and the network diagrams.

These are drawing code, not analysis: each function composes a figure from constants and from the
device archive, and none of them fits or trains anything.

The drawing bodies are carried over verbatim. What changed:

* each cell became a function that returns its ``Figure`` instead of calling the
  notebook's ``finish(...)`` helper, which is the contract plan section 4 sets for
  plotting code: the notebook displays the figure exactly once and the saver
  writes that same object.
* the notebook-only plumbing (``finish``, ``finish_asset``, ``record_skipped``,
  ``NOTEBOOK_NAME``) is gone. ``finish_asset`` registered a pre-authored raster
  rather than drawing anything, and no raster ships, so nothing was lost by
  dropping it.
* imports the cell inherited from earlier cells are now explicit.

These are schematics: they take no data and encode no measurement. They are here
so the release can regenerate its own diagrams, not because they are evidence.
"""

from mnn_torch import archives as paths
import json

from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import ScaledTranslation
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch,
                                Polygon, Rectangle)

__all__ = ["msnn_architecture", "snn_schematic",
    "iv_sweeps", "iv_nonlinearity", "device_prior", "training_curves", "STATIC_CONDITION_STYLE", "homeostasis_architecture", "feature_maps", "confusion_faults"]


def msnn_architecture():
    """Abstract architecture of the memristive spiking network used for MNIST.

    Returns the ``Figure``; canonical output name ``fig_snn-arch.png``.

    What it draws. A 28x28 MNIST image is flattened to a 784-dimensional rate-coded
    input, feeding a single 100-unit memristive (crossbar) hidden layer of leaky
    integrate-and-fire (LIF) neurons, then a 10-unit LIF output layer read out by a
    cross-entropy loss. The hidden layer's synapses are a memristive crossbar, drawn
    as a small G-matrix glyph, which is the feature the figure is meant to convey.

    Palette: ideal/structure teal-green #3aa07a, memristive indigo #2f4b8f,
    ink #2b2b2b, input amber-red spikes #c75c2e, on white at 300 dpi.
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


    INK    = "#2b2b2b"
    GREEN  = "#3aa07a"     # Teal-green (structure / output)
    MEMR   = "#2f4b8f"     # Indigo (memristive hidden layer)
    SPIKE  = "#c75c2e"     # Input rate-coded spikes
    GREY   = "#6f7680"
    LGREY  = "#c8d0d8"

    rng = np.random.default_rng(3)

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.4)
    ax.axis("off")


    def arrow(p0, p1, color=INK, lw=1.2, ms=10, z=3, ls="-", alpha=1.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                     color=color, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0,
                     alpha=alpha))


    # ---------------- (1) input MNIST digit + flatten ----------------
    # a small "7"-like MNIST glyph as a pixel grid
    gx = np.linspace(0, 1, 12)
    xx, yy = np.meshgrid(gx, gx)
    img = np.zeros((12, 12))
    img[2, 2:10] = 1.0                      # Top stroke
    for r in range(3, 11):                  # Diagonal down-left
        c = int(9 - (r - 2) * 0.7)
        img[r, max(c, 1):c + 2] = 1.0
    ax.imshow(img, cmap="gray_r", extent=(0.4, 1.9, 2.6, 4.1), zorder=3,
              interpolation="nearest")
    ax.add_patch(Rectangle((0.4, 2.6), 1.5, 1.5, fill=False, edgecolor=INK,
                 lw=1.2, zorder=4))
    ax.text(1.15, 2.25, "input\n$28\\times28$", fontsize=8.5, ha="center", va="top",
            color=INK)

    # Rate-coded input spikes feeding the network
    arrow((2.0, 3.35), (3.05, 3.35), color=SPIKE, lw=1.5, ms=11)
    for xx0 in np.sort(rng.uniform(2.15, 2.9, 5)):
        ax.plot([xx0, xx0], [3.42, 3.62], color=SPIKE, lw=1.3, zorder=5,
                solid_capstyle="butt")
    ax.text(2.5, 4.0, "flatten\n784", fontsize=8.0, ha="center", va="bottom",
            color=GREY, style="italic")


    def neuron_column(x, n_draw, y_lo, y_hi, color, fill="white", r=0.16, z=5):
        ys = np.linspace(y_lo, y_hi, n_draw)
        for y in ys:
            ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=color,
                         lw=1.4, zorder=z))
        return ys


    # ---------------- (2) input layer (representative nodes) ----------------
    xin = 3.4
    yin = neuron_column(xin, 6, 1.2, 5.5, GREY, r=0.13)
    # Ellipsis to indicate 784
    ax.text(xin, 0.85, "$\\vdots$", fontsize=11, ha="center", va="center", color=GREY)

    # ---------------- (3) memristive hidden layer (crossbar) ----------------
    xhid = 6.4
    yhid = neuron_column(xhid, 5, 1.6, 5.1, MEMR, fill="#eaf0fb", r=0.17)
    # Dense connections input -> hidden, drawn faint
    for y0 in yin:
        for y1 in yhid:
            ax.plot([xin + 0.13, xhid - 0.17], [y0, y1], color=MEMR, lw=0.35,
                    alpha=0.30, zorder=2)
    # Memristive-crossbar glyph above the hidden column
    cb_x, cb_y, cb_w, cb_h = 5.7, 5.45, 1.4, 0.75
    ax.add_patch(FancyBboxPatch((cb_x, cb_y), cb_w, cb_h,
                 boxstyle="round,pad=0.02,rounding_size=0.06",
                 facecolor="#eaf0fb", edgecolor=MEMR, lw=1.2, zorder=4))
    for i in range(4):
        ax.plot([cb_x + 0.15, cb_x + cb_w - 0.15],
                [cb_y + 0.18 + i * 0.13] * 2, color=MEMR, lw=0.8, zorder=5)
    for j in range(5):
        ax.plot([cb_x + 0.2 + j * 0.25] * 2,
                [cb_y + 0.12, cb_y + cb_h - 0.1], color=GREEN, lw=0.8, zorder=5)
    ax.text(cb_x + cb_w / 2, cb_y + cb_h + 0.12, "memristive crossbar $G_{ij}$",
            fontsize=7.8, ha="center", va="bottom", color=MEMR, style="italic")
    ax.text(xhid, 0.95, "hidden\n100 LIF", fontsize=8.5, ha="center", va="top",
            color=MEMR, fontweight="bold")

    # ---------------- (4) output layer ----------------
    xout = 9.2
    yout = neuron_column(xout, 10, 1.5, 5.2, GREEN, fill="#e7f4ee", r=0.135)
    for y0 in yhid:
        for y1 in yout:
            ax.plot([xhid + 0.17, xout - 0.135], [y0, y1], color=GREEN, lw=0.35,
                    alpha=0.28, zorder=2)
    ax.text(xout, 0.95, "output\n10 LIF", fontsize=8.5, ha="center", va="top",
            color=GREEN, fontweight="bold")

    # ---------------- (5) readout / cross-entropy ----------------
    arrow((xout + 0.2, 3.35), (10.4, 3.35), color=INK, lw=1.4, ms=11)
    ax.add_patch(FancyBboxPatch((10.45, 2.85), 1.45, 1.0,
                 boxstyle="round,pad=0.02,rounding_size=0.08",
                 facecolor="white", edgecolor=INK, lw=1.3, zorder=5))
    ax.text(11.17, 3.35, "softmax\ncross-\nentropy", fontsize=7.8, ha="center",
            va="center", color=INK, linespacing=1.15, zorder=6)

    # Layer band labels along the top
    ax.text(xin, 5.95, "input layer", fontsize=8.5, ha="center", color=GREY)
    ax.text(xhid, 5.95, "", fontsize=8.5, ha="center")   # (crossbar glyph labels it)
    ax.text(xout, 5.6, "output layer", fontsize=8.5, ha="center", color=GREEN)
    return fig


def snn_schematic():
    """One neuron of a spiking network: weighted inputs, and the membrane over time.

    What it deliberately does not draw: a topology diagram, which would duplicate the
    architecture figure; a membrane reset to a drawn reset value; refractory windows, which the
    model does not have; and time in milliseconds, when a timestep carries no physical duration
    until the relaxation is introduced. Instead the reset subtracts the threshold, time is
    unnumbered, and the panels are encode / integrate-and-fire rather than a topology repeat.

    It lives in its own module for the same reason the three standalone producers do: it was
    written as a script with its own vocabulary of drawing helpers, and inlining it here mangled
    names and dropped imports. Delegating keeps the verified drawing code untouched.
    """
    from . import _schematic
    out = _schematic.build()
    return out[0] if isinstance(out, tuple) else out


#: Voltage at which every state's reference conductance is extracted. This is not a
#: free choice: :func:`mnn_torch.training.precompute_device_params` fits the archived
#: device prior with ``ref_voltage=0.1``, so ``device_R`` in ``static.npz`` IS ``V/I``
#: at this bias. Changing it here would break the cross-check in
#: :func:`_measured_iv_family` rather than silently move the figures, which is the
#: point of doing the cross-check.
REF_VOLTAGE = 0.1

#: Top of the low-bias window, in volts. Also not free: it is both the crossbar read
#: voltage ``k_V`` and the upper edge of the window ``devices.load_SiOx_curves`` hands
#: the Poole-Frenkel fit, so it is the one bias at which the archived fit and the
#: network's own operating point coincide.
READ_VOLTAGE = 0.5

#: Voltage step of the measurement, in volts. Verified against the file rather than
#: trusted: both extraction biases below are reached by an integer index computed from
#: this step, so an off-by-one would quietly move them and nothing downstream would
#: notice. :func:`_measured_iv_family` asserts the sweeps really are on this grid.
VOLTAGE_STEP = 0.005

#: A zero-bias reading is amplifier offset, not conduction, and it is signed: nine of
#: the 53 states read negative at 0 V. Any bias at which that offset is more than this
#: fraction of the reading is marked as offset-dominated in
#: :func:`iv_nonlinearity` (a), rather than left to be mistaken for
#: sub-Ohmic conduction. The threshold is a disclosure device, not a filter: no sample
#: is ever dropped for failing it.
OFFSET_FRACTION = 0.10


#: The reference bias of the registered nonlinearity, in volts. The registered definition
#: defines a state's nonlinearity as the conductance ratio across a doubling of bias,
#: ``gamma = G(2 V_ref) / G(V_ref)``, and the producer of the deposited nonlinearity render used
#: ``V_ref = 0.25`` V. Because ``2 * V_ref`` must be :data:`READ_VOLTAGE` for gamma to be
#: the ratio that definition fixes, :func:`iv_nonlinearity` asserts that doubling rather
#: than assuming it.
GAMMA_REF_VOLTAGE = 0.25


def _measured_iv_family():
    """The measured SiOx multistate I-V sweeps, tied to the archived device prior.

    Why this reads the ``.mat`` and not ``static.npz``. The archive carries the device
    as a *parameterisation* -- ``device_c`` and ``device_d_epsilon``, a Poole-Frenkel
    pair fitted per state over 0 to 0.5 V on 49 curvature-screened states. It carries no
    measured sample at all. The two figures below are about the measurement itself, out
    to the 3.1 V stop voltage and including the four states the screen rejects, so no
    array in any archive can serve them and the shipped fixture is the only source. A
    prior audit established specifically that substituting the Poole-Frenkel model for
    these panels is wrong, which is why the model appears here only as an explicitly
    labelled overlay in :func:`iv_nonlinearity` (b).

    Returns a dict with, in measurement order (``devices.load_SiOx_multistate`` flips
    the file's state axis, which is stored last-sweep-first):

    ``V``, ``I``
        ``(53, 799)`` volts and amperes, NaN-padded. The sweeps are ragged: state *k*
        runs from 0 V to a stop voltage of ``0.5 + 0.05 k`` V and so carries
        ``101 + 10 k`` finite samples, NaN thereafter. Mask with ``valid``; never assume
        a rectangle.
    ``valid``
        ``(53, 799)`` bool, ``isfinite(V)``, asserted to describe the current column too.
    ``R``
        ``(53,)`` ohms, ``V/I`` at :data:`REF_VOLTAGE`. This is the state label the
        figures colour by, and it is the same quantity as the archive's ``device_R``.
    ``vstop``
        ``(53,)`` volts, each sweep's stop voltage.
    ``screened``
        ``(53,)`` bool, True where ``devices.clean_experimental_data`` keeps the state.
        Exactly 49 are True; the four False ones are drawn but excluded from every
        comparison against the archived fit, because the fit never saw them.
    ``fit_c``, ``fit_d_epsilon``
        the archived 49-state prior, reordered onto ``R[screened]`` so that row *j*
        belongs to the sweep it was fitted to. The archive stores these sorted by
        ascending R with no index back to the measurement, so the alignment is recovered
        here and then verified, not assumed.
    ``G_on``, ``G_off``, ``i_ref``, ``i_read``
        the archived conductance window, and the two column indices.

    What is asserted, and why each one earns its place.

    * ``device_R`` is re-derived from the fixture and compared bit for bit against the
      archive's own column, which is what establishes that the fixture is the source the
      archive was fitted from -- see the third item. A digest over the file would say the
      bytes match; this says the quantity matches, which is the thing that has to hold.
    * the voltage grid really is :data:`VOLTAGE_STEP`, monotone and anchored at zero, so
      that the two integer column indices are the two extraction biases.
    * ``device_R`` is re-derived from the measurement and must match bit for bit in
      float32 -- not merely be close. It does. That is what makes the alignment above
      sound rather than plausible: the archived prior's resistance column is recoverable
      from the shipped sweeps, so each fitted ``(c, d_epsilon)`` pair can be put back
      beside the curve it came from.
    * the screen keeps 49 states, the count the sidecar records, and the recovered
      alignment reproduces ``device_R`` a second time through the inverse permutation.
    * ``device_G_on`` is ``1/min(R)``, and ``device_G_off`` is ``G_on / 5``. The second is
      the one worth stating out loud: ``G_off`` is not a measured state. It is the
      conductance window's lower edge, fixed by the ``ratio=5`` default in
      ``effects.compute_PooleFrenkel_parameters``, and a reader who took it for the most
      resistive sweep would misread :func:`iv_sweeps` (b) by three decades.
    """
    from mnn_torch import devices

    z = np.load(_archive("device"), allow_pickle=False)
    try:
        arch = {k: z[k].copy() for k in ("siox_screened_R", "siox_screened_c", "siox_screened_d_epsilon",
                                        "conductance_on", "conductance_off")}
    finally:
        z.close()
    meta = _sidecar("device")

    # The sweeps and the fit live in the same archive and were written together, so what has to
    # be checked is that the array really is the 53-state family this figure indexes.
    with _np.load(_archive("device"), allow_pickle=False) as dz:
        raw = _np.asarray(dz["siox_sweeps"], dtype=float)      # (sample, column, state)
    declared = meta["siox"]["n_states_measured"]
    if raw.shape[-1] != declared:
        raise AssertionError(
            f"the device archive holds {raw.shape[-1]} measured states but declares "
            f"{declared}; this figure draws the whole measured family")
    # Reproduce the deposited loader exactly, including the flip. It does three things:
    # Reverses the state order, transposes to (column, state, sample), and keeps the first two
    # columns as current and voltage. Taking the columns without the flip leaves the 53 states
    # in the opposite order, and because this figure colours
    # by state index that silently swaps the low- and high-resistance ends of the ramp.
    exp = _np.transpose(_np.flip(raw, axis=2), (1, 2, 0))[:2]   # (2, 53, 799): [0]=I, [1]=V
    I, V = _np.asarray(exp[0], float), _np.asarray(exp[1], float)
    valid = np.isfinite(V)
    if not np.array_equal(valid, np.isfinite(I)):
        raise AssertionError("voltage and current are padded to different lengths; one "
                             "ragged mask cannot describe both columns")

    i_ref = int(round(REF_VOLTAGE / VOLTAGE_STEP))
    i_read = int(round(READ_VOLTAGE / VOLTAGE_STEP))
    for state in range(V.shape[0]):
        v = V[state, valid[state]]
        if v[0] != 0.0 or not np.allclose(np.diff(v), VOLTAGE_STEP, rtol=0, atol=1e-6):
            raise AssertionError(
                f"state {state} is not a 0 V-anchored {VOLTAGE_STEP} V sweep: it starts "
                f"at {v[0]!r} and steps by {np.unique(np.round(np.diff(v), 6))}")
    if not (np.allclose(V[:, i_ref], REF_VOLTAGE, rtol=0, atol=1e-6)
            and np.allclose(V[:, i_read], READ_VOLTAGE, rtol=0, atol=1e-6)):
        raise AssertionError(
            f"column {i_ref} is not {REF_VOLTAGE} V and/or column {i_read} is not "
            f"{READ_VOLTAGE} V in every state; every extraction below is misplaced")

    R = V[:, i_ref] / I[:, i_ref]
    vstop = np.nanmax(V, axis=1)

    # Which states the archived fit was allowed to see. Run the package's own screen
    # rather than a copy of its threshold, because it is that screen which produced the
    # 49. It returns the kept subset and no indices, so the kept states are identified
    # by matching their current windows back into the full set.
    window = exp[:, :, :i_read + 1]
    keep = devices.clean_experimental_data(window)
    screened = np.zeros(V.shape[0], bool)
    screened[[j for j in range(V.shape[0])
              if any(np.array_equal(window[0, j], keep[0, m])
                     for m in range(keep.shape[1]))]] = True
    # The screened-state count is now a named field of the device archive's own summary
    if int(screened.sum()) != int(meta["siox"]["n_states_screened"]):
        raise AssertionError(
            f"the curvature screen keeps {int(screened.sum())} of {V.shape[0]} states "
            f"but the archive fitted {meta['n_states']}")

    # Align the archive's R-sorted prior onto the screened sweeps, then prove it.
    order = np.argsort(R[screened], kind="stable")
    if not np.array_equal(R[screened][order].astype(np.float32), arch["siox_screened_R"]):
        raise AssertionError(
            "device_R is not recoverable from the shipped sweeps: re-derived "
            f"{R[screened][order].astype(np.float32)[:3]}... against archived "
            f"{arch['siox_screened_R'][:3]}... The archived prior cannot be tied to a state, so "
            "neither figure may draw it beside the measurement.")
    inv = np.empty(order.size, int)
    inv[order] = np.arange(order.size)                # Screened state -> archive row
    if not np.array_equal(arch["siox_screened_R"][inv], R[screened].astype(np.float32)):
        raise AssertionError(
            "the recovered permutation does not put each archived fit back beside its "
            "own sweep; (b) would compare a fit against a different state's curve")

    g_on, g_off = float(arch["conductance_on"]), float(arch["conductance_off"])
    if not np.isclose(g_on, 1.0 / R.min(), rtol=1e-6, atol=0):
        raise AssertionError(f"device_G_on {g_on!r} is not 1/min(R) = {1.0 / R.min()!r}")
    if not np.isclose(g_off, g_on / 5.0, rtol=1e-6, atol=0):
        raise AssertionError(
            f"device_G_off {g_off!r} is not device_G_on/5 = {g_on / 5.0!r}. That edge is "
            "a defined ratio and not a measured state, and (b)'s key says so.")

    return {"V": V, "I": I, "valid": valid, "R": R, "vstop": vstop,
            "screened": screened,
            "fit_c": arch["siox_screened_c"][inv].astype(float),
            "fit_d_epsilon": arch["siox_screened_d_epsilon"][inv].astype(float),
            "G_on": g_on, "G_off": g_off, "i_ref": i_ref, "i_read": i_read}


def _resistance_ramp(R):
    """``(per-state colours, truncated cmap, log norm)`` for a family coloured by R.

    The house sequential ramp is capped at
    :data:`~mnn_torch.figstyle.SEQUENTIAL_LINE_MAX` for strokes, and these 53 curves are
    strokes, so the ramp is truncated once and both the curve colours and the colourbar
    are drawn from that same truncated map. Sampling the curves from a capped window
    while building the key from the full ramp is exactly how a colourbar comes to
    mis-key its own figure by two ramp positions.

    Resistance spans 3.8 decades here, so the norm is logarithmic: on a linear norm the
    forty most resistive states would be one indistinguishable colour.
    """
    import matplotlib as mpl

    from .common import SEQUENTIAL_CMAP, SEQUENTIAL_LINE_MAX

    cmap = mpl.colors.ListedColormap(
        SEQUENTIAL_CMAP(np.linspace(0.10, SEQUENTIAL_LINE_MAX, 256)),
        name="mrl_fill_stroke")
    norm = mpl.colors.LogNorm(vmin=float(np.min(R)), vmax=float(np.max(R)))
    return [cmap(norm(r)) for r in np.asarray(R, float)], cmap, norm


def _resistance_colorbar(fig, axes, cmap, norm):
    """One colourbar for the state colour, shared by both panels of a figure.

    Shared rather than duplicated because the colour means the same thing in both
    panels of both figures; two keys for one encoding implies a
    difference between them.
    """
    import matplotlib.pyplot as plt

    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                       pad=0.015, fraction=0.045, aspect=26)
    bar.set_label(rf"low-bias resistance, $R({REF_VOLTAGE:g}\,$V$)$  ($\Omega$)",
                  fontsize=7.4)
    bar.ax.tick_params(labelsize=7.0)
    return bar


def iv_sweeps():
    """Measured SiOx I-V sweeps across the successive programmed states.

    Returns the ``Figure``; canonical output name ``fig1_iv-sweeps.png``.

    What the file actually contains, which is not 53 repeats. Each of the 53 sweeps runs
    from 0 V to its own stop voltage, the stop voltage advancing from 0.5 V to 3.1 V in
    50 mV steps. Every curve is therefore a different excursion, and each successive one
    both goes further and finds the device in a different state -- the low-bias
    resistance climbs from 289.8 ohm to 1.905 Mohm across the family, monotonically
    enough that stop voltage and state rank together at Spearman +0.92. Panel (a) shows
    the family; panel (b) shows which state each sweep was in, so the two are not
    conflated.

    (a) ``|I|`` against ``V``, logarithmic in current, one line per state, coloured by
        that state's low-bias resistance. The log axis is not cosmetic: the family spans
        3.8 decades of resistance, and on a linear current axis the fifty resistive
        states collapse onto zero and the panel shows two curves. Note that the current
        in the more conductive sweeps turns over before the stop voltage is reached --
        the sweeps are strictly forward, monotone in bias, with no return branch (this
        is asserted), so that descent is a change of state during the sweep and not a
        hysteresis loop being drawn back over itself. No mechanism is claimed for it
        here.

        The zero-bias sample is the one thing the log axis cannot carry, and the
        assertion at the end records why that is harmless: the nine states whose current
        at 0 V is negative are negative only at 0 V, where the reading is amplifier
        offset rather than conduction. No sample at any non-zero bias is dropped, and
        the function raises if one ever would be.

    (b) each state's low-bias resistance against its sweep's stop voltage. The band is
        the conductance window the crossbar is actually programmed into, ``1/G_on`` to
        ``1/G_off`` taken from the archive -- 289.8 ohm to 1.449 kohm, which only the
        first dozen sweeps reach. This panel is here rather than in a caption sentence
        because the 3.8-decade family in (a) is not the range the network uses, and the
        two are easy to conflate; :func:`iv_nonlinearity` then turns on that distinction.

    The four states ``devices.clean_experimental_data`` rejects are drawn thin and
    dashed in (a) and crossed in (b). They are part of the measurement, so hiding them
    would overstate how clean the family is; they are excluded from every comparison
    with the archived fit, because the fit never saw them.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from .common import (PALETTE, apply_style, compact_legend, house_grid, panel,
                           require_no_floating_text)
    apply_style()

    fam = _measured_iv_family()
    V, I, valid = fam["V"], fam["I"], fam["valid"]
    R, vstop, screened = fam["R"], fam["vstop"], fam["screened"]
    colours, cmap, norm = _resistance_ramp(R)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.8, 3.4), layout="constrained")

    # --- (a) the family ----------------------------------------------------------
    dropped_at_zero = 0
    for state in range(V.shape[0]):
        m = valid[state]
        v, i = V[state, m], I[state, m]
        drawable = i > 0
        dropped_at_zero += int(np.count_nonzero(~drawable & (v == 0.0)))
        if np.any(~drawable & (v > 0.0)):
            raise AssertionError(
                f"state {state} has non-positive current at the non-zero bias(es) "
                f"{v[~drawable & (v > 0.0)]}; the log axis would be dropping a "
                "conduction sample, not an offset reading")
        ax_a.plot(v[drawable], i[drawable],
                  lw=0.85 if screened[state] else 0.7,
                  ls="-" if screened[state] else (0, (2.2, 1.8)),
                  color=colours[state], alpha=0.95,
                  zorder=3 if screened[state] else 4)
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.0, float(vstop.max()) * 1.02)
    ax_a.set_xlabel("bias, $V$ (V)")
    ax_a.set_ylabel(r"current, $|I|$ (A)")
    house_grid(ax_a)
    # The rejected states are keyed on the panel that draws them as lines
    compact_legend(
        ax_a,
        handles=[Line2D([], [], color=PALETTE["ink"], lw=0.85, ls="-"),
                 Line2D([], [], color=PALETTE["ink"], lw=0.7, ls=(0, (2.2, 1.8)))],
        labels=[f"kept by the curvature screen ({int(screened.sum())})",
                f"rejected ({int((~screened).sum())}), drawn anyway"],
        where="auto", fontsize=7.0, shorten_labels=False)

    # --- (b) which state each sweep was in, and the window the network uses -------
    r_on, r_off = 1.0 / fam["G_on"], 1.0 / fam["G_off"]
    ax_b.axhspan(r_on, r_off, color=PALETTE["grid"], alpha=0.55, lw=0, zorder=0)
    ax_b.axhline(r_off, color=PALETTE["reference"], lw=0.9, ls="--", zorder=1)
    ax_b.axhline(r_on, color=PALETTE["reference"], lw=0.9, ls="-", zorder=1)
    ax_b.scatter(vstop[screened], R[screened], s=22,
                 c=[colours[j] for j in np.where(screened)[0]],
                 edgecolors=PALETTE["ink"], linewidths=0.35, zorder=3)
    ax_b.scatter(vstop[~screened], R[~screened], s=30, marker="x", linewidths=1.0,
                 color=PALETTE["ink"], zorder=4)
    ax_b.set_yscale("log")
    ax_b.set_xlabel(r"sweep stop voltage, $V_\mathrm{stop}$ (V)")
    ax_b.set_ylabel(rf"low-bias resistance, $R({REF_VOLTAGE:g}\,$V$)$  ($\Omega$)")
    house_grid(ax_b)
    # shorten_labels is off: each label's number is the entry's content, and the
    # generic tail trim removes exactly the parenthetical that carries it
    compact_legend(
        ax_b,
        handles=[Line2D([], [], color=PALETTE["reference"], lw=0.9, ls="-"),
                 Line2D([], [], color=PALETTE["reference"], lw=0.9, ls="--"),
                 Line2D([], [], color=PALETTE["ink"], lw=0, marker="x", ms=5.0,
                        mew=1.0)],
        labels=[rf"$1/G_\mathrm{{on}}$, {r_on:.1f} $\Omega$",
                rf"$1/G_\mathrm{{off}}$, {r_off / 1e3:.3f} k$\Omega$ "
                rf"({int(np.count_nonzero(R <= r_off))} states inside)",
                "rejected by the screen"],
        where="auto", fontsize=7.0, shorten_labels=False)

    _resistance_colorbar(fig, (ax_a, ax_b), cmap, norm)
    panel(ax_a, "a")
    panel(ax_b, "b")
    # Every statistic on this figure is in a key, the colourbar or the caption
    require_no_floating_text(fig)
    if dropped_at_zero != 9:
        raise AssertionError(
            f"the log axis dropped {dropped_at_zero} zero-bias samples, not the 9 this "
            "docstring and the caption account for; recount before publishing")
    return fig


def iv_nonlinearity():
    """Departure from Ohmic conduction in the low-bias window, by state.

    Returns the ``Figure``; canonical output name ``fig_iv-nonlinearity.png``.

    The measure is registered, not chosen here. The registered definition gives the
    nonlinearity of a state as a conductance ratio across a doubling of bias::

        Gamma = G(2 V_ref) / G(V_ref),   V_ref = 0.25 V,   G(V) = I(V) / V

    Which for this measurement grid is ``0.5 * I(0.5 V) / I(0.25 V)``. An Ohmic state
    gives ``gamma == 1``. This is the same quantity the deposited render's producer
    computed -- 1.0201 to 1.8137 across the family, which is the range printed on
    the deposited render's colourbar -- so no new estimator is introduced here and the
    rebuilt panel is comparable to the published one. Both extraction biases fall on
    exact grid columns, so the original's ``np.interp`` and the direct indexing used here
    agree to zero difference (checked over all 53 states).

    (a) the flatness view, from which gamma can be read directly. Each state's chord
        conductance is normalised by its own value at the registered ``V_ref``::

            G(V) / G(0.25 V)

        An Ohmic state is then a flat line at 1, and the height of a curve at 0.5 V IS
        its gamma. Both of those are asserted exactly rather than described: the curve
        passes through 1 at 0.25 V by construction, and its value at 0.5 V equals the
        gamma plotted in (b) for the same state, which is what ties the two panels
        together.

        Two things about this panel are easy to misread, so both are marked and asserted:

        * a curve below 1 under ``V_ref`` is not sub-Ohmic conduction. For a superlinear
          I-V the chord conductance rises with bias, so normalising at 0.25 V necessarily
          puts a state under 1 beneath that bias and over it above. The assertion is on
          the median across states, strictly below 1 at every sampled bias under the pin
          and strictly above at every one over it, so it tests that structure rather than
          any single noisy curve.
        * the scatter in the leftmost samples is the signed zero-bias offset, which
          reaches 68% of the reading at 5 mV and falls under 4% by 50 mV. The band marks
          where it exceeds :data:`OFFSET_FRACTION` of the reading for any state. Nothing
          is filtered; the band is a disclosure, not a screen.

        0 V itself is excluded because ``G = I/V`` is undefined there.

    (b) gamma against low-bias resistance, and -- clearly labelled as the fit, not the
        measurement -- the same registered ratio computed from the archived Poole-Frenkel
        prior through ``effects.compute_PooleFrenkel_current``, the very function whose
        ``curve_fit`` produced ``device_c`` and ``device_d_epsilon``. It is evaluated at
        the two measured biases on the 49 states it was fitted to, so the line is the
        fit's own prediction rather than a re-derivation of it.

    The panel exists because those two disagree in sign. Measured nonlinearity grows
    with resistance (Spearman +0.76 over all 53 states, +0.84 over the 49 the fit saw;
    the key quotes the 53, which is what the markers show). The most conductive state, at
    289.8 ohm, has gamma 1.03 and is Ohmic to three per cent; the most resistive has
    1.53. The archived fit runs the other way, at -0.94, putting its strongest
    nonlinearity -- gamma 4.91, some 4.8x the measurement -- precisely on the most
    conductive state. Since the conductance window the crossbar is programmed into is the
    conductive end, the band drawn here and in :func:`iv_sweeps` (b), a figure that showed
    only the fit would assert a large nonlinearity exactly where the measurement shows
    almost none. That is the substitution a prior audit rejected, and drawing both is how
    this panel keeps the rejection visible instead of restating it as prose.

    Both facts are asserted, in the same spirit as every other check in this release. The
    unusual thing is that these assertions protect a disagreement: the panel's whole claim
    is the sign inversion, so if the archive ever changed such that the two agreed, this
    function must raise rather than draw a figure whose caption had quietly become false.

    Two disclosed departures from the deposited render, both to be read as choices:

    * it split the low-bias curves across two panels by a median-current cut, purely
      because three decades of current do not fit on one linear axis. Normalising by each
      state's own chord conductance removes the need for the cut, which was arbitrary and
      had no meaning of its own, and puts all 53 states on one axis.
    * it coloured by gamma. This colours by low-bias resistance instead, so that colour
      means one thing across the state-sweep and nonlinearity figures, and because
      resistance is the abscissa of
      the claim in (b). gamma is not lost: it is the y-axis of (b) and the height at
      0.5 V in (a).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.stats import spearmanr

    from mnn_torch.devices import compute_PooleFrenkel_current
    from .common import (PALETTE, apply_style, compact_legend, house_grid, panel,
                           require_no_floating_text)
    apply_style()

    fam = _measured_iv_family()
    V, I, valid = fam["V"], fam["I"], fam["valid"]
    R, screened = fam["R"], fam["screened"]
    i_read = fam["i_read"]
    i_gam = int(round(GAMMA_REF_VOLTAGE / VOLTAGE_STEP))
    colours, cmap, norm = _resistance_ramp(R)

    # The biases come from the voltage column, never from the module constants. The
    # fixture stores voltage as float32 promoted to float64, so its nominal 0.25 V column
    # is 0.25000000372. Dividing by the nominal bias leaves a 1.5e-8 residue -- physically
    # nothing, but enough to fail the two exact assertions below, and those are worth more
    # kept exact than loosened: an off-by-one in either column is what they exist to catch.
    v_gam, v_read = V[:, i_gam], V[:, i_read]
    for name, col in (("V_ref", v_gam), ("2 V_ref", v_read)):
        if np.unique(col).size != 1:
            raise AssertionError(
                f"the {name} column is not one bias across states ({np.unique(col)}); "
                "gamma would not be the same ratio for every state")
    v_gam0, v_read0 = float(v_gam[0]), float(v_read[0])
    if not np.isclose(v_read0, 2.0 * v_gam0, rtol=1e-6, atol=0):
        raise AssertionError(
            f"gamma is a ratio across a DOUBLING of bias, but the two columns are "
            f"{v_gam0!r} and {v_read0!r} V; gamma as drawn is not the registered gamma")

    # The registered ratio, on the measurement. Indexing rather than interpolating, which the check
    # in the docstring establishes is the same thing on this grid.
    g_ref = I[:, i_gam] / v_gam
    gamma = (I[:, i_read] / v_read) / g_ref

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.8, 3.4), layout="constrained")

    # --- (a) chord conductance, normalised at V_ref: flat means Ohmic --------------
    cols = np.arange(V.shape[1])
    ratios, offset_dominated = [], np.zeros(V.shape[1], bool)
    for state in range(V.shape[0]):
        m = valid[state] & (V[state] > 0.0) & (cols <= i_read)
        v = V[state, m]
        ratio = (I[state, m] / v) / g_ref[state]
        ratios.append(ratio)
        offset_dominated[m] |= abs(I[state, 0]) / np.abs(I[state, m]) > OFFSET_FRACTION
        # (a) and (b) must be the same number for the same state, or the panels are
        # about two different quantities that happen to share a name
        if ratio[-1] != gamma[state]:
            raise AssertionError(
                f"state {state}: the curve in (a) reaches {ratio[-1]!r} at "
                f"{v[-1]!r} V but (b) plots gamma {gamma[state]!r}")
        if ratio[i_gam - 1] != 1.0:
            raise AssertionError(
                f"state {state}: the curve in (a) is {ratio[i_gam - 1]!r} at the "
                f"registered V_ref instead of exactly 1; the normalisation has slipped "
                "off the reference column")
        ax_a.plot(v, ratio, lw=0.85 if screened[state] else 0.7,
                  ls="-" if screened[state] else (0, (2.2, 1.8)),
                  color=colours[state], alpha=0.95,
                  zorder=3 if screened[state] else 4)
    v_win = V[0, 1:i_read + 1]
    median_ratio = np.median(np.vstack(ratios), axis=0)
    v_offset = float(V[0, np.max(np.where(offset_dominated)[0])])

    ax_a.axvspan(0.0, v_offset, color=PALETTE["grid"], alpha=0.55, lw=0, zorder=0)
    ax_a.axhline(1.0, color=PALETTE["reference"], lw=1.0, ls="--", zorder=5)
    ax_a.axvline(v_gam0, color=PALETTE["ink"], lw=0.8, ls=":", zorder=2)
    ax_a.set_xlim(0.0, v_read0 * 1.02)
    ax_a.set_xlabel("bias, $V$ (V)")
    ax_a.set_ylabel(r"$G(V)\,/\,G(V_\mathrm{ref})$")
    house_grid(ax_a)
    compact_legend(
        ax_a,
        handles=[Line2D([], [], color=PALETTE["reference"], lw=1.0, ls="--"),
                 Line2D([], [], color=PALETTE["ink"], lw=0.8, ls=":"),
                 Line2D([], [], color=PALETTE["grid"], lw=6.0, alpha=0.55),
                 Line2D([], [], color=PALETTE["ink"], lw=0.7, ls=(0, (2.2, 1.8)))],
        labels=[r"Ohmic, flat at 1",
                rf"$V_\mathrm{{ref}} = {v_gam0:g}$ V (ratio $\equiv 1$)",
                rf"offset-dominated ($V \leq {v_offset:.3f}$ V)",
                f"rejected by the screen ({int((~screened).sum())})"],
        where="auto", fontsize=7.0, shorten_labels=False, ncol=1)

    # The structure of (a), asserted on the median so no single noisy curve decides it
    below = (v_win > v_offset) & (v_win < v_gam0)
    above = v_win > v_gam0
    if not (np.all(median_ratio[below] < 1.0) and np.all(median_ratio[above] > 1.0)):
        raise AssertionError(
            "the median chord-conductance ratio no longer sits below 1 under V_ref and "
            f"above it over: max below is {median_ratio[below].max():.4f}, min above is "
            f"{median_ratio[above].min():.4f}. The caption explains the sub-1 left half "
            "as superlinearity seen from beneath the pin; re-check that reading.")

    # --- (b) gamma against R: the measurement, then the labelled fit ---------------
    r_screened = R[screened]
    g_fit_ref = compute_PooleFrenkel_current(v_gam0, fam["fit_c"],
                                             fam["fit_d_epsilon"]) / v_gam0
    gamma_fit = (compute_PooleFrenkel_current(v_read0, fam["fit_c"],
                                              fam["fit_d_epsilon"]) / v_read0) / g_fit_ref
    srt = np.argsort(r_screened)
    rho_meas = float(spearmanr(R, gamma).statistic)
    rho_fit = float(spearmanr(r_screened, gamma_fit).statistic)

    ax_b.axvspan(1.0 / fam["G_on"], 1.0 / fam["G_off"], color=PALETTE["grid"],
                 alpha=0.55, lw=0, zorder=0)
    ax_b.axhline(1.0, color=PALETTE["reference"], lw=1.0, ls="--", zorder=2)
    ax_b.plot(r_screened[srt], gamma_fit[srt], lw=1.5, ls=(0, (4.0, 2.0)),
              color=PALETTE["exponential"], zorder=3)
    ax_b.scatter(r_screened, gamma[screened], s=22,
                 c=[colours[j] for j in np.where(screened)[0]],
                 edgecolors=PALETTE["ink"], linewidths=0.35, zorder=4)
    ax_b.scatter(R[~screened], gamma[~screened], s=30, marker="x", linewidths=1.0,
                 color=PALETTE["ink"], zorder=5)
    ax_b.set_xscale("log")
    # Gamma is linear: it spans 1 to 5, where a log axis buys nothing and spends its
    # tick labels on "4 x 10^0"
    ax_b.set_xlabel(rf"low-bias resistance, $R({REF_VOLTAGE:g}\,$V$)$  ($\Omega$)")
    ax_b.set_ylabel(r"nonlinearity, $\gamma = G(2V_\mathrm{ref})/G(V_\mathrm{ref})$")
    house_grid(ax_b)
    compact_legend(
        ax_b,
        handles=[Line2D([], [], color=PALETTE["device"], lw=0, marker="o", ms=4.2,
                        mec=PALETTE["ink"], mew=0.35),
                 Line2D([], [], color=PALETTE["exponential"], lw=1.5,
                        ls=(0, (4.0, 2.0))),
                 Line2D([], [], color=PALETTE["grid"], lw=6.0, alpha=0.55)],
        labels=[rf"measured, {V.shape[0]} states, $\rho$ {rho_meas:+.2f}",
                rf"archived PF fit, {int(screened.sum())} states, "
                rf"$\rho$ {rho_fit:+.2f}",
                "crossbar conductance window"],
        where="auto", fontsize=7.0, shorten_labels=False, ncol=1)

    _resistance_colorbar(fig, (ax_a, ax_b), cmap, norm)
    panel(ax_a, "a")
    panel(ax_b, "b")
    require_no_floating_text(fig)

    # --- the claim the caption makes, asserted -------------------------------------
    if not (rho_meas > 0.5 > -0.5 > rho_fit):
        raise AssertionError(
            "the measured nonlinearity and the archived fit no longer disagree in sign: "
            f"Spearman(R, gamma) is {rho_meas:+.3f} measured against {rho_fit:+.3f} for "
            "the fit. This panel and its caption are built on that inversion; re-read "
            "the archive before re-drawing.")
    j_on = int(np.argmin(r_screened))
    over = float(gamma_fit[j_on] / gamma[screened][j_on])
    if not over > 3.0:
        raise AssertionError(
            f"at the most conductive state ({r_screened[j_on]:.1f} ohm) the archived fit "
            f"predicts gamma {gamma_fit[j_on]:.2f} against a measured "
            f"{gamma[screened][j_on]:.2f}, only {over:.2f}x; the caption states that the "
            "fit over-predicts the nonlinearity there several-fold, which is the reason "
            "this panel draws both.")
    return fig


#: The two archived static conditions, in drawing order, with the house colour role each
#: takes and the label its legend entry carries. The role assignment is not decorative:
#: ``ideal`` is the abstract arm -- synapses that are exact numbers, no device in the loop
#: -- so it takes the palette's ``exponential`` indigo, the role the house reserves for an
#: abstract comparator, while ``memristive_pf`` pushes current through the fitted
#: Poole-Frenkel I-V of the measured device and therefore takes the device green. A
#: condition present in the archive but absent here is an error, not a default colour:
#: the archive's ``fault`` arm was never part of these two figures and must not silently
#: appear in them.
STATIC_CONDITION_STYLE = {
    "ideal": ("exponential", "ideal conductance"),
    "memristive_pf": ("device", "memristive (Poole-Frenkel)"),
}


def training_curves():
    """Hardware-aware training of both architectures, as one four-panel figure.

    Test loss and test accuracy against epoch for the dense and the convolutional network,
    ideal conductance against the measured Poole-Frenkel response, drawn as one figure rather
    than two so the four panels are lettered once and the canvas height is chosen here.

    It lives in its own module for the same reason the standalone producers do: it validates
    the deposited history against the sidecar before drawing, and that gate is the point of it.
    Returns the ``Figure``.
    """
    from . import _training_curves
    out = _training_curves.build()
    return out[0] if isinstance(out, tuple) else out
