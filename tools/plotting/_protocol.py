"""fig_protocol -- what is trained, and what is swapped afterwards.

The one reading this figure must deliver. Panels (a) and (b) show the two networks with a
bracket spanning everything that is trained. Panel (c) shows the same chain with a bracket
spanning everything that is frozen, and exactly one block outside that bracket, marked as the
thing that is exchanged. A reader who looks only at the brackets should get the protocol.

Why this is a complete redraw, not an edit. The previous version drew neuron circles on axes
whose x and y scales differed by a factor of about 1.45 -- roughly 2.3 in across ten data units
against 2.1 in up six and a half -- so every ``Circle`` came out visibly oblong and the boxes
read as crude squares. Two things fix that class of defect at the source rather than by
adjusting numbers:

* ``set_aspect("equal")`` on every panel, with the coordinate ranges chosen to match the
  panel's physical aspect, so a circle is a circle and a square is a square;
* no round glyphs at all. Layers are rounded bars and synapses are rounded boxes, both drawn
  with ``FancyBboxPatch``, so nothing in the figure depends on an aspect ratio being right.

The visual grammar, held across all three panels
    tall thin rounded bar   a layer of units; its label is the layer width
    wide rounded box        a synapse; its label is the map it applies
    grey fill               ideal, non-volatile, and identical between the two replays
    GREEN                   the class-output layer, in every panel and in both of its states
    square bracket below    the span of a statement about training: "trained", or "frozen"
    green bracket above     a statement about the class-output layer: "ideal", or "swapped"

Green marks the same element throughout, not one of its states. The class-output layer is green
in all three panels, because it is one layer whose treatment changes rather than two different
components: ideal and non-volatile while the network is trained, volatile and exchanged
afterwards. Which of those two states applies is said by the bracket above it -- "ideal" in (a)
and (b), "swapped" in (c) -- so the colour carries identity and the bracket carries state.
Colouring it grey during training would make the trained output layer and the replayed one look
like unrelated blocks, hiding the fact that the mapping is onto the same layer.

Why the volatile element is last in every chain. It is the class-output layer in both networks
-- ``fc2`` 64->10 in the dense one and ``fc1`` 32->10 in the convolutional one -- so exactly one
fading state stands between the stimulus and the class decision. Drawing it first, upstream of
the hidden layer, would make the attribution unreadable.

And why no membrane is drawn decaying. Neuronal state is reset before every probe; that is what
leaves the volatile layer as the only surviving sample-dependent state. The decay profiles
attach to the volatile block and to nothing else.

NO data. The two profiles come from their closed forms, so the shapes compared are the real
ones: the measured stretched exponential, and the exponential of equal implemented mean
lifetime, 23.4285 s. No axis is numbered. The ITO measurement supplies the decay shape only;
the array and its static electrical model are SiOx, which the caption states.
"""
from __future__ import annotations

import pathlib as _pathlib

_DATA = _pathlib.Path(__file__).resolve().parents[2] / "data"

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from .common import PALETTE, apply_style, smallest_pt

OUT = Path(__file__).parent / "fig_protocol.pdf"   # Not with_suffix(): this file is *_source.py

GREEN = PALETTE["device"]           # The volatile layer, and the measured decay
NAVY = PALETTE["exponential"]       # Exponential of equal implemented mean lifetime
INK = PALETTE["ink"]
GREY = PALETTE["control"]
FILL = "#eaeef2"                    # Ideal, non-volatile
FILL_V = "#e7f6f1"                  # Volatile
RULE = PALETTE["grid"]

TAU_KWW, BETA_KWW = 16.033, 0.6225
TAU_EXP = 23.4285                   # Implemented mean lifetime, not the analytic 23.0323

TITLE_PT, LABEL_PT, SMALL_PT = 8.6, 7.2, 6.8

#: Panel coordinate box. The panels are ~2.33 in wide, so at ten units across one unit is
#: 0.233 in and an equal-aspect panel 1.94 in tall spans 8.32 units. Both are set explicitly
#: and ``set_aspect("equal")`` enforces the correspondence.
XMAX, YMAX = 10.0, 8.32

BASE = 4.30                          # Vertical centre of every chain
BAR_W, BAR_H = 0.46, 2.05            # a layer
BOX_H = 1.44                         # a synapse


def bar(ax, x, label, *, colour=INK, fill=FILL):
    """A layer: tall thin rounded bar, labelled with its width underneath."""
    ax.add_patch(FancyBboxPatch((x, BASE - BAR_H / 2), BAR_W, BAR_H,
                                boxstyle="round,pad=0,rounding_size=0.16",
                                fc=fill, ec=colour, lw=0.9, zorder=4,
                                mutation_aspect=1.0))
    ax.text(x + BAR_W / 2, BASE - BAR_H / 2 - 0.30, label, fontsize=SMALL_PT, color=INK,
            ha="center", va="top")
    return x + BAR_W


def synapse(ax, x, w, top, bottom, *, green=False):
    """A synapse: wide rounded box, labelled with the map it applies.

    ``green`` marks the class-output layer, which is the same layer in all three panels.
    """
    ax.add_patch(FancyBboxPatch((x, BASE - BOX_H / 2), w, BOX_H,
                                boxstyle="round,pad=0,rounding_size=0.18",
                                fc=FILL_V if green else FILL, ec=GREEN if green else INK,
                                lw=1.5 if green else 0.9, zorder=4, mutation_aspect=1.0))
    for dy, txt in ((0.26, top), (-0.34, bottom)):
        ax.text(x + w / 2, BASE + dy, txt, fontsize=SMALL_PT,
                color=GREEN if green else INK, ha="center", va="center", zorder=5)
    return x + w


def link(ax, x0, x1, *, colour=INK):
    """The plain connector between blocks. Short, so it never carries a label."""
    ax.annotate("", xy=(x1, BASE), xytext=(x0, BASE),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9,
                                shrinkA=0.0, shrinkB=0.0), zorder=3)


def bracket(ax, x0, x1, y, label, *, colour=INK, depth=0.28, pt=LABEL_PT, style=None):
    """A square bracket spanning ``x0``..``x1``, labelled below its centre.

    Drawn from line segments rather than an arrowstyle bracket, because the arrowstyle
    variants size their jaws in points and so change shape when the panel is resized, which is
    exactly the coupling this figure is trying to remove.
    """
    xm = 0.5 * (x0 + x1)
    ax.plot([x0, x0, x1, x1], [y + depth, y, y, y + depth], color=colour, lw=0.9,
            solid_capstyle="butt", zorder=3)
    ax.text(xm, y - 0.26, label, fontsize=pt, color=colour, ha="center", va="top",
            style=style or "normal", linespacing=1.25)


def bracket_above(ax, x0, x1, y, label, *, colour=GREEN, depth=0.28, pt=LABEL_PT,
                  style="italic"):
    """``bracket`` inverted: jaws point down at the blocks, label sits above.

    Used in the space between a panel title and its chain, so a statement about one block can
    be made without competing with the training bracket underneath.
    """
    xm = 0.5 * (x0 + x1)
    ax.plot([x0, x0, x1, x1], [y - depth, y, y, y - depth], color=colour, lw=0.9,
            solid_capstyle="butt", zorder=3)
    ax.text(xm, y + 0.24, label, fontsize=pt, color=colour, ha="center", va="bottom",
            style=style)


def frames(ax, x, n=8):
    """The eight ordered input frames, as an offset stack of plain squares."""
    s, dx, dy = 0.52, 0.105, 0.085
    # Centred on the chain. The stack's own height is (n-1)*dy + s, so it is centred from that
    # rather than anchored to the bar bottom, which is what left it sitting low against its
    # neighbours: the offsets accumulate upward, so a bottom anchor puts the stack's midline
    # below BASE by half the accumulated offset.
    y0 = BASE - ((n - 1) * dy + s) / 2.0
    for i in range(n):
        ax.add_patch(Rectangle((x + i * dx, y0 + i * dy), s, s, fc="white", ec=GREY,
                               lw=0.8, zorder=4 + i * 0.01))
    return x + (n - 1) * dx + s


def profile(t, kind):
    if kind == "kww":
        return np.exp(-((t / TAU_KWW) ** BETA_KWW))
    return np.exp(-t / TAU_EXP)


def cartridge(ax, x, y, w, h):
    """The two interchangeable decay profiles, in a rounded frame above the volatile block."""
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=0.16",
                                fc="white", ec=GREY, lw=0.9, zorder=4,
                                mutation_aspect=1.0))
    px0, px1 = x + 0.30, x + w - 0.30
    py0, py1 = y + 0.26, y + h - 0.26
    t = np.linspace(0.0, 40.0, 300)
    for kind, colour, ls in (("kww", GREEN, "-"), ("exp", NAVY, (0, (3.6, 1.6)))):
        ax.plot(px0 + (px1 - px0) * t / 40.0, py0 + (py1 - py0) * profile(t, kind),
                color=colour, lw=1.5, ls=ls, zorder=5, solid_capstyle="round")
    ax.plot([px0, px0], [py0, py1], color=RULE, lw=0.7, zorder=4)
    ax.plot([px0, px1], [py0, py0], color=RULE, lw=0.7, zorder=4)


# ---------------------------------------------------------------- panels --
def panel_a(ax):
    """The dense network, with a bracket over everything that is trained."""
    ax.set_title("a   TemporalMSNN pre-training", fontsize=TITLE_PT, loc="left",
                 pad=4, color=INK)
    x = 0.42
    x = bar(ax, x, "578")
    link(ax, x + 0.08, x + 0.52)
    x = synapse(ax, x + 0.60, 2.28, "dense", r"$578{\to}64$")
    link(ax, x + 0.08, x + 0.52)
    x = bar(ax, x + 0.60, "64")
    link(ax, x + 0.08, x + 0.52)
    out0 = x + 0.60
    x = synapse(ax, out0, 2.28, "output", r"$64{\to}10$", green=True)
    out1 = x
    link(ax, x + 0.08, x + 0.52)
    x = bar(ax, x + 0.60, "10")
    bracket(ax, 0.42, x, 2.28, "trained together\nno device, hold or probe", style="italic")
    bracket_above(ax, out0, out1, 6.20, "ideal")


def panel_b(ax):
    """The convolutional network, same grammar and the same bracket."""
    ax.set_title("b   TemporalMCSNN pre-training", fontsize=TITLE_PT, loc="left",
                 pad=4, color=INK)
    x = frames(ax, 0.34)
    ax.text(0.34 + 0.62, BASE - BAR_H / 2 - 0.30, "8 frames", fontsize=SMALL_PT, color=INK,
            ha="center", va="top")
    link(ax, x + 0.06, x + 0.44)
    x = synapse(ax, x + 0.50, 1.40, "conv", "4 ch")
    link(ax, x + 0.06, x + 0.40)
    x = synapse(ax, x + 0.46, 1.40, "conv", "8 ch")
    link(ax, x + 0.06, x + 0.40)
    x = bar(ax, x + 0.46, "32")
    link(ax, x + 0.06, x + 0.40)
    out0 = x + 0.46
    x = synapse(ax, out0, 1.82, "output", r"$32{\to}10$", green=True)
    out1 = x
    link(ax, x + 0.06, x + 0.40)
    x = bar(ax, x + 0.46, "10")
    bracket(ax, 0.34, x, 2.28, "trained together\nno device, hold or probe", style="italic")
    bracket_above(ax, out0, out1, 6.20, "ideal")


def panel_c(ax):
    """After training: one bracket for what is frozen, one block outside it for what is swapped."""
    ax.set_title("c   Kernel swap post-training", fontsize=TITLE_PT, loc="left",
                 pad=4, color=INK)
    x = 0.40
    x = bar(ax, x, "input")   # Either architecture's input: this panel is shared by both
    link(ax, x + 0.08, x + 0.52)
    x_enc0 = x + 0.60
    x = synapse(ax, x_enc0, 2.26, "encoder", "as trained")
    x_frozen_end = x
    link(ax, x + 0.08, x + 0.52)
    x_v0 = x + 0.60
    x = synapse(ax, x_v0, 2.72, "volatile", "output layer", green=True)
    x_v1 = x
    link(ax, x + 0.08, x + 0.52)
    x = bar(ax, x + 0.60, "10")

    # What is frozen, and what is not
    bracket(ax, 0.40, x_frozen_end, 2.28, "fixed")
    bracket(ax, x_v0, x_v1, 2.28, "swapped", colour=GREEN, style="italic")

    # The two profiles, installed into the block below them
    cartridge(ax, x_v0 - 0.62, 6.10, 3.96, 1.78)
    ax.annotate("", xy=(0.5 * (x_v0 + x_v1), BASE + BOX_H / 2 + 0.10),
                xytext=(0.5 * (x_v0 + x_v1), 6.02),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0,
                                linestyle=(0, (2.6, 1.7)), shrinkA=0.0, shrinkB=0.0),
                zorder=3)
    ax.text(x_v0 - 0.80, 7.36, "measured\ndecay", fontsize=SMALL_PT, color=GREEN,
            ha="right", va="center", linespacing=1.3)
    ax.text(x_v0 - 0.80, 6.36, "equal-mean\nexponential", fontsize=SMALL_PT, color=NAVY,
            ha="right", va="center", linespacing=1.3)


def build():
    apply_style()
    fig = plt.figure(figsize=(7.15, 2.42))
    gs = fig.add_gridspec(1, 3, wspace=0.05, left=0.008, right=0.992, top=0.90, bottom=0.02)
    for i, fn in enumerate((panel_a, panel_b, panel_c)):
        ax = fig.add_subplot(gs[0, i])
        ax.set_xlim(0, XMAX)
        ax.set_ylim(0, YMAX)
        ax.set_aspect("equal")          # a circle is a circle; a square is a square
        ax.axis("off")
        fn(ax)
    return fig


def audit(fig, *, pad_pt=1.0):
    """Overlapping labels, labels outside their panel, and labels crossing a block edge.

    Text extents depend on the font and the panel width, so they cannot be estimated while the
    coordinates are written -- a collision is invisible in the source and has to be measured on
    the rendered canvas. A label overlapping a block must be wholly inside it, or it is clipped.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for pi, ax in enumerate(fig.axes, start=1):
        ab = ax.get_window_extent(renderer=r)
        boxes = [(t, t.get_window_extent(renderer=r)) for t in ax.texts
                 if t.get_text().strip()]
        for i in range(len(boxes)):
            ti, bi = boxes[i]
            for j in range(i + 1, len(boxes)):
                tj, bj = boxes[j]
                if bi.padded(pad_pt).overlaps(bj.padded(pad_pt)):
                    bad.append(f"panel {pi}: LABELS OVERLAP {ti.get_text()[:24]!r} <-> "
                               f"{tj.get_text()[:24]!r}")
        for t, b in boxes:
            if not (ab.containsx(b.x0) and ab.containsx(b.x1)):
                bad.append(f"panel {pi}: LABEL PAST SIDE EDGE {t.get_text()[:32]!r}")
            elif not (ab.containsy(b.y0) and ab.containsy(b.y1)):
                bad.append(f"panel {pi}: LABEL PAST TOP/BOTTOM {t.get_text()[:32]!r}")
        for p in ax.patches:
            pb = p.get_window_extent(renderer=r)
            if not (ab.containsx(pb.x0) and ab.containsx(pb.x1)
                    and ab.containsy(pb.y0) and ab.containsy(pb.y1)):
                bad.append(f"panel {pi}: BLOCK OUTSIDE PANEL {type(p).__name__}")
        for t, b in boxes:
            for p in ax.patches:
                pb = p.get_window_extent(renderer=r)
                if b.overlaps(pb) and not (pb.containsx(b.x0) and pb.containsx(b.x1)
                                           and pb.containsy(b.y0) and pb.containsy(b.y1)):
                    bad.append(f"panel {pi}: LABEL CROSSES A BLOCK EDGE "
                               f"{t.get_text()[:26]!r}")
                    break

    # Titles: left-aligned, so a long one runs off the canvas or into the next panel, and
    # neither shows up in the checks above because a title is not in ax.texts.
    #
    # It must be the left-title artist. ``set_title(loc="left")`` does not write ``ax.title``
    # -- that is the centre title, which stays empty here and reports zero width, so checking
    # it would pass any left title whatever its width. The left title lives on
    # ``ax._left_title``; it is private, so it is fetched defensively and the check states
    # loudly if it cannot be found rather than silently passing.
    fb = fig.get_window_extent(renderer=r)
    tb = []
    for i, ax in enumerate(fig.axes, start=1):
        art = getattr(ax, "_left_title", None) or ax.title
        if not art.get_text().strip():
            if ax.get_title(loc="left").strip():
                bad.append(f"panel {i}: TITLE CHECK CANNOT REACH THE TITLE ARTIST")
            continue
        tb.append((i, art, art.get_window_extent(renderer=r)))
    for i, t, b in tb:
        if b.x1 > fb.x1 or b.x0 < fb.x0:
            bad.append(f"panel {i}: TITLE RUNS OFF THE CANVAS {t.get_text()[:40]!r}")
        if b.y1 > fb.y1:
            bad.append(f"panel {i}: TITLE RUNS OFF THE TOP {t.get_text()[:40]!r}")
    for a in range(len(tb)):
        for c in range(a + 1, len(tb)):
            if tb[a][2].padded(1.0).overlaps(tb[c][2].padded(1.0)):
                bad.append(f"TITLES OVERLAP {tb[a][1].get_text()[:26]!r} <-> "
                           f"{tb[c][1].get_text()[:26]!r}")
    return bad


def main():
    fig = build()
    problems = audit(fig)
    fig.savefig(OUT)
    w, h = fig.get_size_inches()
    print(f"  wrote {OUT.name}   canvas {w:.2f} x {h:.2f} in   aspect equal on all panels")
    print(f"  smallest glyph {smallest_pt(fig):.2f} pt   "
          f"prints at {smallest_pt(fig) * (178.0 / 25.4) / w:.2f} pt at 178 mm")
    if problems:
        print(f"\n  {len(problems)} LAYOUT DEFECTS")
        for p in problems:
            print(f"    {p}")
    else:
        print("  layout clean")
    return 1 if problems else 0
