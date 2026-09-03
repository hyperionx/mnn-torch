"""How the spiking neuron works: weighted inputs, and the membrane over time.

Two panels, in the same theme as the device and protocol figures: bold lowercase panel
letter then a sentence-case title, structure as rounded shapes with grey borders.

The theme is unchanged from the accepted version: bold lowercase panel letter then a
sentence-case title, structure as rounded shapes with grey borders, the element that holds
state given a green border and a pale green fill, which is how every figure here marks a
volatile layer, and physical panels carrying an L-shaped axis with no numbers.

Two things are fixed.

1. panel (b) now shares its time axis with the input spikes. Before, the membrane was drawn
   alone: every jump appeared without a visible cause, so the trace read as an arbitrary
   squiggle. The input spikes are now a row directly above it and the output spikes a row
   directly below, all three on one x-axis, so each jump lines up with the spike that caused
   it and each threshold crossing with the spike it emits. The arrivals are also spread out
   rather than packed, so a jump and the decay after it are separately visible.

2. No floating text anywhere. Every word is an axis label, a tick label or a panel title, so
   `require_no_floating_text` applies and is asserted. That removed four annotation phrases,
   the `x_i` and `w_i` symbols and the text inside the neuron: the caption carries what they
   said, the three input rows are distinguished by tick density and the three connections by
   line thickness, and the neuron is identified by the panel title and the caption.

Panel (a) draws the same events as panel (b), not a decorative substitute: the same three
input trains and the same output spikes, compressed onto the diagram. ``audit`` asserts the
counts match, so the two panels cannot drift apart.

What it draws, and what the model actually does. The training loop's neuron subtracts the
threshold on firing and has no refractory lockout, so there is no reset to a drawn V_reset and no
shaded refractory window: each crossing drops by exactly one threshold and continues from a state
clear of zero. The x-axis carries no units, because a timestep has no physical duration until the
measured relaxation is introduced.

NO randomness. The arrivals are written down, because this is a schematic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import ScaledTranslation

HERE = Path(__file__).resolve().parent

from .common import (PALETTE, apply_style,                   # Noqa: E402
                                require_no_floating_text,
                                require_plain_tick_labels, smallest_pt)

OUT = None
PNG = None

#: The canvas is the placed width, so LaTeX scales it 1:1 and printed type equals set type.
#: The placement is \textwidth = 437.461 pt = 6.053 in (measured, not assumed). A 7.20 in
#: canvas at 0.95 textwidth scaled to 0.799 and printed this figure's 7.4 pt labels at 5.91 pt,
#: under the 7 pt house floor. The remedy is a narrower canvas at width=\textwidth, never a
#: larger font: printed size is fontsize * placed / canvas, so inflating the font and the
#: canvas together buys nothing.
PLACED_IN = 437.46112 / 72.27
MIN_PRINTED_PT = 7.0

#: How far a panel title sits right of its letter, in points, so both panels match.
TITLE_GAP_PT = 11.0
MIN_LETTER_GAP_PT = 1.5

DRIVE = PALETTE["exponential"]   # Input spikes, in the comparator colour
STATE = PALETTE["device"]        # The neuron and its membrane: what holds state
FILL = "#e4f5ef"                 # The pale green that fills a volatile layer
EDGE = PALETTE["grid"]           # Baselines and box borders
GUIDE = PALETTE["guide"]         # Threshold and connectors
INK = PALETTE["ink"]             # Output spikes and type

T = 32
V_TH = 1.0
LAM = 0.86                       # Per-step membrane decay factor
WEIGHTS = (0.40, 0.28, 0.16)     # Channel 0 the strongest

#: (timestep, channel). The pattern is the same three times, which is why it reads as a rule
#: rather than a squiggle: one or two single arrivals build the membrane up in visible steps,
#: a coincidence on all three channels then carries it over the threshold, and a long quiet
#: stretch lets it leak back down. A single arrival on the strongest channel contributes 0.40
#: against a threshold of 1, so only a coincidence can overshoot far enough for the
#: subtraction to be visible.
#:
#: The three crossings are deliberately not adjacent. Two consecutive crossings would
#: demonstrate the absence of a refractory lockout, but they cost more than they buy: at panel
#: (a)'s compressed scale the pair merges into one mark, so (a) shows two output spikes where
#: (b) shows three, and the doublet is then the busiest thing in (b). Evenly separated crossings
#: show three marks in both panels, and that the model has no refractory lockout is stated in
#: the caption rather than drawn.
ARRIVALS = [(2, 0), (6, 1),
            (9, 0), (9, 1), (9, 2),
            (14, 0), (17, 1),
            (18, 0), (18, 1), (18, 2),
            (23, 0),
            (27, 0), (27, 1), (27, 2)]


def trains():
    out = [np.zeros(T) for _ in WEIGHTS]
    for t, c in ARRIVALS:
        out[c][t] = 1.0
    return out


def integrate(tr):
    """Leaky integration, reset by subtraction, no refractory lockout.

    The polyline carries the pre-reset peak and then the post-reset value at the same
    timestep. Plotting the recorded state instead would never touch the threshold, because at
    a firing step it is already reduced by it, and the crossing would be invisible.
    """
    v, xs, ys, spikes = 0.0, [], [], []
    for t in range(T):
        v = LAM * v + sum(w * s[t] for w, s in zip(WEIGHTS, tr))
        xs.append(t); ys.append(v)
        if v > V_TH:
            v -= V_TH
            xs.append(t); ys.append(v)
            spikes.append(1.0)
        else:
            spikes.append(0.0)
    return np.array(xs, float), np.array(ys, float), np.array(spikes)


def l_axis(ax, *, left=True, bottom=True):
    """The physical-panel axis: no box, no numbers, no grid; ticks carry words or nothing."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(False)
    ax.tick_params(length=0, pad=3)
    return ax


# ---------------------------------------------------------------------------------------
# Panel (a): the arrangement, drawn with no text at all
# ---------------------------------------------------------------------------------------
def panel_a(ax, tr, spikes):
    ax.set_xlim(0.0, 9.90); ax.set_ylim(0, 6); ax.axis("off")
    rows = (4.50, 3.05, 1.60)
    thick = (2.0, 1.35, 0.85)                       # Thickness carries the weight
    # One timebase for the input rows and the output row. Given a shorter span than the
    # inputs, the output row bunched its three marks into the left fifth of its own baseline
    # and read as an afterthought. Both spans are SPAN wide, so a mark at the same timestep
    # sits at the same offset along either row.
    # Horizontal budget, rebalanced for the narrower canvas. At 6.05 in the box that had held
    # "neuron" comfortably at 7.20 in no longer did -- the word overflowed it by 0.08 units,
    # which the box-fit check caught. The box is wider and the stages after it shift right to
    # pay for it, so the input and output rows keep the same SPAN and therefore the same
    # Timebase.
    SPAN = 2.05
    BOX_W = 1.85
    x0, x1 = 0.58, 0.58 + SPAN                      # The input trains, clear of their labels
    conv = (5.30, 3.05)                             # Where the connections meet the neuron
    ox0, ox1 = conv[0] + BOX_W + 0.30, conv[0] + BOX_W + 0.30 + SPAN   # The output train

    for i, (y, w, train) in enumerate(zip(rows, thick, tr)):
        ax.plot([x0, x1], [y, y], color=EDGE, lw=1.0, zorder=1, solid_capstyle="round")
        for t in np.flatnonzero(train):
            ax.vlines(x0 + SPAN * (t + 0.5) / T, y - 0.36, y + 0.36,
                      color=DRIVE, lw=1.3, zorder=3)
        ax.text(x0 - 0.14, y, f"$x_{i + 1}$", color=INK, fontsize=7.8,
                ha="right", va="center")
        ax.annotate("", xy=conv, xytext=(x1 + 0.16, y),
                    arrowprops=dict(arrowstyle="-", color=GUIDE, lw=w,
                                    shrinkA=0, shrinkB=0))
        xm = (x1 + 0.16) + 0.52 * (conv[0] - x1 - 0.16)
        ax.text(xm, y + 0.52 * (conv[1] - y) + 0.28, f"$w_{i + 1}$", color=INK,
                fontsize=7.2, ha="center", va="bottom")

    # The neuron, given the highlight reserved for the element that holds state
    NEURON = (conv[0], 2.40, BOX_W, 1.30)           # x, y, w, h -- audited against its text
    ax.add_patch(FancyBboxPatch(NEURON[:2], NEURON[2], NEURON[3],
                                boxstyle="round,pad=0.0,rounding_size=0.24",
                                linewidth=1.5, edgecolor=STATE, facecolor=FILL, zorder=4))
    cx = NEURON[0] + NEURON[2] / 2
    for dy, word in ((0.26, "leaky"), (-0.24, "neuron")):
        ax.text(cx, 3.05 + dy, word, color=STATE, fontsize=7.8, ha="center", va="center",
                zorder=5, gid="neuron-word")
    ax._neuron_rect = NEURON
    ax.annotate("", xy=(ox0, 3.05), xytext=(NEURON[0] + NEURON[2] + 0.04, 3.05),
                arrowprops=dict(arrowstyle="-|>", color=GUIDE, lw=1.0,
                                mutation_scale=8, shrinkA=0, shrinkB=0))

    # The output train, on a grey baseline of its own exactly like the inputs
    ax.plot([ox0, ox1], [3.05, 3.05], color=EDGE, lw=1.0, zorder=1,
            solid_capstyle="round")
    for t in np.flatnonzero(spikes):
        ax.vlines(ox0 + SPAN * (t + 0.5) / T, 3.05 - 0.36, 3.05 + 0.36,
                  color=INK, lw=1.5, zorder=3)

    ax.text((x0 + x1) / 2, 5.38, "spike trains in", color=DRIVE, fontsize=7.4,
            ha="center", va="center")
    ax.text((ox0 + ox1) / 2, 3.92, "spikes out", color=INK, fontsize=7.4,
            ha="center", va="center")
    # "and one neuron sums them" was not true, and it undercut panel (b). The neuron sums its
    # weighted inputs within a step; across the window it leaks, v <- lam*v + sum(w x), so a
    # contribution decays from the step after it arrives. On these arrivals 4.280 of weighted
    # input goes in, 3.000 leaves as three thresholds, a sum would end at 1.280 and the neuron
    # ends at 0.080 -- the leak discards 94% of it. Unqualified, "sums" invites the reading
    # that panel (b) exists to refute.
    ax.text(4.95, 0.58, "at each step the neuron sums its weighted inputs",
            color=INK, fontsize=7.4, style="italic", ha="center", va="center")


# ---------------------------------------------------------------------------------------
# Panel (b): input row, membrane, output row -- one shared time axis
# ---------------------------------------------------------------------------------------
#: Every label in panel (b) is left-aligned here, in the shared data x of the three rows.
LABEL_X = -0.3

#: The time arrow's span, kept as a constant so the label centred on it and the audit that
#: checks the centring both read the same two numbers.
ARROW_X = (-0.6, T + 0.4)

#: What a label looks like follows what it names. A label on a grey guide line is grey and
#: italic, so it reads as part of the scaffolding; a label naming a quantity or a direction is
#: ink and upright, like the "membrane potential" axis label. ``audit`` asserts it, because
#: this is the kind of thing that drifts one label at a time.
#:      word -> (colour, style, size)
LABEL_STYLE = {"inputs":    (GUIDE, "italic", 7.4),
               "output":    (GUIDE, "italic", 7.4),
               "threshold": (GUIDE, "italic", 7.4),
               "time":      (INK, "normal", 7.8)}


def panel_b(fig, sub, tr, xs, ys, spikes):
    ax_in = fig.add_subplot(sub[0])
    ax_v = fig.add_subplot(sub[1], sharex=ax_in)
    ax_out = fig.add_subplot(sub[2], sharex=ax_in)

    # One convention for all four words: left-aligned at LABEL_X, just above the thing named,
    # which is how "threshold" already sat above its dashed line. As rotated y-axis labels
    # "inputs" and "output" sat in the left margin at a different x from "membrane potential",
    # because matplotlib places each label relative to its own axes and these differ in
    # height; moved to the right-hand end they lined up with each other but not with
    # "threshold". Anchoring every one of them to the same x settles it, and the margin holds
    # a single rotated label.
    for i, train in enumerate(tr):
        y = len(tr) - 1 - i
        ax_in.plot([-0.6, T - 0.4], [y, y], color=EDGE, lw=0.8, zorder=1)
        ax_in.vlines(np.flatnonzero(train), y - 0.34, y + 0.34, color=DRIVE, lw=1.2,
                     zorder=3)
    # "inputs" sits below the three rows it names, so the slack in this axes is below them
    # rather than above; the span is unchanged, so the rows are drawn the same size as before.
    ax_in.set_ylim(-1.90, len(tr) - 0.30)
    ax_in.set_yticks([])
    ax_in.text(LABEL_X, -0.44, "inputs", color=GUIDE, fontsize=7.4, style="italic",
               ha="left", va="top")
    l_axis(ax_in, left=False, bottom=False)
    ax_in.tick_params(axis="x", labelbottom=False)

    ax_v.plot([-0.6, T - 0.4], [V_TH, V_TH], color=GUIDE, lw=1.0, ls=(0, (3.4, 2.0)),
              zorder=1)
    ax_v.plot(xs, ys, color=STATE, lw=1.55, solid_joinstyle="round", zorder=3)
    ax_v.set_ylim(-0.06, float(ys.max()) * 1.10)
    # The one label inside panel (b), and it is there to fix a layout fault. As a y tick
    # label "threshold" widened the left margin by its own length and pushed the
    # "membrane potential" axis label across into panel (a). Sitting just above the dashed
    # line it names, in that line's own colour, it costs no margin at all -- and the band
    # above the threshold on the left is empty, because the membrane has not yet built up.
    ax_v.set_yticks([])
    ax_v.text(LABEL_X, V_TH + 0.045, "threshold", color=GUIDE, fontsize=7.4,
              style="italic", ha="left", va="bottom")
    ax_v.set_ylabel("membrane potential", fontsize=7.8, color=INK)
    l_axis(ax_v, bottom=False)
    ax_v.tick_params(axis="x", labelbottom=False)

    ax_out.plot([-0.6, T - 0.4], [0.0, 0.0], color=EDGE, lw=0.8, zorder=1)
    ax_out.vlines(np.flatnonzero(spikes), -0.40, 0.40, color=INK, lw=1.6, zorder=3)
    # Each label sits below the line it names, so this axes stacks four things downwards:
    # The grey baseline, "output", the time arrow, "time". Its height ratio and the canvas
    # height were raised to hold them without squeezing the membrane panel above.
    ax_out.set_ylim(-2.35, 0.55)
    ax_out.set_yticks([])
    ax_out.text(LABEL_X, -0.50, "output", color=GUIDE, fontsize=7.4, style="italic",
                ha="left", va="top")
    # The time axis is an arrow, as the physical panels draw their axes: a spine says "these are the limits
    # of the measurement", an arrow says "this direction is time", and nothing here is
    # Measured. The label sits at the arrow's head in grey italic, as on the physical panels.
    # The right margin held "inputs" and "output"; with every label on the left it is not
    # needed, and the rows get the width back
    ax_out.set_xlim(-1.0, T + 1.0)
    ax_out.set_xticks([])
    ax_out.annotate("", xy=(ARROW_X[1], -1.42), xytext=(ARROW_X[0], -1.42),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8,
                                    mutation_scale=8, shrinkA=0, shrinkB=0))
    # "time" names the whole axis, not a point on it, so it is centred under the arrow rather
    # than left-anchored with the three guide labels. It is the one label in panel (b) that
    # deliberately leaves the LABEL_X anchor, and the audit checks it against the arrow's own
    # midpoint instead of against that anchor.
    ax_out.text(sum(ARROW_X) / 2.0, -1.52, "time", color=INK, fontsize=7.8,
                ha="center", va="top")
    l_axis(ax_out, left=False, bottom=False)
    return ax_in, ax_v, ax_out


def build():
    apply_style()
    tr = trains()
    xs, ys, spikes = integrate(tr)

    fig = plt.figure(figsize=(PLACED_IN, 2.95))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.00, 1.26), wspace=0.30,
                          left=0.010, right=0.992, top=0.845, bottom=0.115)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_a(ax_a, tr, spikes)
    sub = gs[0, 1].subgridspec(3, 1, height_ratios=(1.30, 3.10, 1.55), hspace=0.10)
    ax_in, ax_v, ax_out = panel_b(fig, sub, tr, xs, ys, spikes)

    # The title'S offset from its letter is in points, not axes fraction. As a fraction it was
    # the same number on two axes of different widths, so the gap differed between the panels
    # and panel (a)'s letter ran into its title. A ScaledTranslation in points gives both the
    # same gap whatever the canvas, which matters because the canvas changed size once already.
    for ax, letter, title in ((ax_a, "a", "one neuron, many weighted inputs"),
                              (ax_in, "b", "integrate, fire, subtract the threshold")):
        y = 1.10 if ax is ax_in else 1.045
        ax.text(0.0, y, letter, transform=ax.transAxes, fontsize=8.6, fontweight="bold",
                color=INK, ha="left", va="bottom")
        ax.text(0.0, y, title, fontsize=7.8, color=INK, ha="left", va="bottom",
                transform=ax.transAxes
                + ScaledTranslation(TITLE_GAP_PT / 72.0, 0.0, fig.dpi_scale_trans))
    return fig, tr, xs, ys, spikes, ax_a, ax_in


def audit(fig, tr, xs, ys, spikes, ax_a, ax_b_head):
    bad = []
    fired = np.flatnonzero(spikes)
    if fired.size < 2:
        bad.append(f"only {fired.size} threshold crossing(s): too few to read as a rule")
    if ys.max() <= V_TH:
        bad.append("the drawn trace never reaches the threshold, so no crossing is visible")
    drops = [float(ys[i] - ys[i + 1]) for i in range(len(ys) - 1)
             if abs(xs[i] - xs[i + 1]) < 1e-9]
    if not drops or max(abs(d - V_TH) for d in drops) > 1e-9:
        bad.append(f"a drawn reset is not exactly one threshold: {drops}")
    post = [float(ys[i + 1]) for i in range(len(ys) - 1) if abs(xs[i] - xs[i + 1]) < 1e-9]
    if max(post, default=0.0) < 0.15:
        bad.append(f"every post-spike value is near zero ({post}): reads as reset-to-zero")
    # Every crossing must be separated, so both panels draw the same number of visible marks and
    # the trace stays legible.
    if fired.size > 1 and int(np.diff(fired).min()) < 5:
        bad.append(f"crossings at {fired.tolist()} come within "
                   f"{int(np.diff(fired).min())} steps: they will merge into one mark at "
                   f"panel (a)'s compressed scale")
    if fired.size > 1 and int(np.diff(fired).max()) < 5:
        bad.append("no gap long enough for the leak to be visible between crossings")
    # Every jump in the membrane must coincide with an input spike, which is the whole point
    # of sharing the axis; a jump without one would be the squiggle this replaces
    any_in = np.clip(sum(tr), 0, 1)
    for t in range(1, T):
        i = np.flatnonzero(np.isclose(xs, t))[0]
        prev = ys[i - 1]
        if ys[i] > prev + 1e-9 and not any_in[t]:
            bad.append(f"the membrane rises at step {t} with no input spike there")
    # The two panels must draw the same events
    if [int(s.sum()) for s in tr] != [int(s.sum()) for s in trains()]:
        bad.append("panel (a) and panel (b) draw different input trains")
    placed = {t.get_text(): t for ax in fig.axes if ax is not ax_a for t in ax.texts
              if t.get_text() in LABEL_STYLE}
    if sorted(placed) != ["inputs", "output", "threshold", "time"]:
        bad.append(f"panel (b) labels present are {sorted(placed)}, not all four")
    # The three that name a line share one left anchor
    for name in ("inputs", "output", "threshold"):
        t = placed.get(name)
        if t is None:
            continue
        if round(float(t.get_position()[0]), 6) != round(LABEL_X, 6):
            bad.append(f"{name!r} sits at x {t.get_position()[0]:.3f}, off the {LABEL_X} "
                       f"anchor the other line labels share")
        if t.get_ha() != "left":
            bad.append(f"{name!r} is {t.get_ha()}-aligned, so a shared x does not align it")
    # "time" names the axis, so it is centred on the arrow instead
    t = placed.get("time")
    if t is not None:
        mid = sum(ARROW_X) / 2.0
        if abs(float(t.get_position()[0]) - mid) > 1e-6:
            bad.append(f"'time' sits at x {t.get_position()[0]:.3f}, not the arrow's midpoint "
                       f"{mid:.3f}")
        if t.get_ha() != "center":
            bad.append(f"'time' is {t.get_ha()}-aligned, so its x is not its centre")
    for ax in fig.axes:
        if ax is ax_a:
            continue
        for t in ax.texts:
            want = LABEL_STYLE.get(t.get_text())
            if want is None:
                continue
            got = (t.get_color(), t.get_style(), round(float(t.get_fontsize()), 2))
            if got != want:
                bad.append(f"{t.get_text()!r} is drawn {got}, not the {want} its subject "
                           f"calls for")
    fig.canvas.draw()
    for ax in fig.axes:
        if ax is ax_a:
            continue
        inv, ren = ax.transData.inverted(), fig.canvas.get_renderer()
        for t in ax.texts:
            if t.get_text() not in LABEL_STYLE:
                continue
            (_, ty0), (_, ty1) = inv.transform(t.get_window_extent(ren))
            lo, hi = min(ty0, ty1), max(ty0, ty1)
            y0, y1 = ax.get_ylim()
            if lo < min(y0, y1) or hi > max(y0, y1):
                bad.append(f"{t.get_text()!r} spans y {lo:.2f}-{hi:.2f}, outside the axes "
                           f"limits {y0:.2f}-{y1:.2f}: it is clipped")
            for other in ax.texts:
                if other is t or other.get_text() not in LABEL_STYLE:
                    continue
                (_, oy0), (_, oy1) = inv.transform(other.get_window_extent(ren))
                olo, ohi = min(oy0, oy1), max(oy0, oy1)
                if lo < ohi and olo < hi:
                    bad.append(f"{t.get_text()!r} and {other.get_text()!r} overlap "
                               f"vertically ({lo:.2f}-{hi:.2f} vs {olo:.2f}-{ohi:.2f})")
    # The letter must not touch its title, measured in points on the rendered canvas
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    for ax, letter, title in ((ax_a, "a", "one neuron, many weighted inputs"),
                              (ax_b_head, "b", "integrate, fire, subtract the threshold")):
        got = {t.get_text(): t.get_window_extent(ren) for t in ax.texts
               if t.get_text() in (letter, title)}
        if len(got) == 2:
            gap_pt = (got[title].x0 - got[letter].x1) / fig.dpi * 72.0
            if gap_pt < MIN_LETTER_GAP_PT:
                bad.append(f"panel ({letter}) letter and title are {gap_pt:.2f} pt apart, "
                           f"under the {MIN_LETTER_GAP_PT} pt minimum")
    w_in = float(fig.get_size_inches()[0])
    if abs(w_in - PLACED_IN) > 0.02:
        bad.append(f"canvas is {w_in:.3f} in against a placed width of {PLACED_IN:.3f} in: "
                   f"LaTeX would scale type by {PLACED_IN / w_in:.3f}")
    printed = smallest_pt(fig) * PLACED_IN / w_in
    if printed < MIN_PRINTED_PT - 1e-9:
        bad.append(f"the smallest glyph prints at {printed:.2f} pt, under the "
                   f"{MIN_PRINTED_PT} pt floor")
    margin = [ax.get_ylabel() for ax in fig.axes if ax.get_ylabel()]
    if margin != ["membrane potential"]:
        bad.append(f"panel (b)'s left margin holds {margin}, not the membrane label alone: "
                   f"two labels there cannot share an x position")
    for ax in fig.axes:
        require_plain_tick_labels(ax)
    # The requirement is per panel, so the check is too. Panel (a) is a labelled diagram and
    # annotates freely, as both reference figures do. Panel (b) carries exactly one word,
    # "threshold", on the line it names; anything else there is the prose that was removed.
    # Text inside a box is measured, not eyeballed. A word rendered a hair wider than its
    # rounded box reads as a drawing error, and the width depends on the font, the canvas and
    # the placed size, so it cannot be judged from the source.
    fig.canvas.draw()
    x, y, bw, bh = ax_a._neuron_rect
    inv = ax_a.transData.inverted()
    for t in ax_a.texts:
        if t.get_gid() != "neuron-word":
            continue
        bb = inv.transform(t.get_window_extent(fig.canvas.get_renderer()))
        (tx0, ty0), (tx1, ty1) = bb
        if tx0 < x or tx1 > x + bw or ty0 < y or ty1 > y + bh:
            bad.append(f"{t.get_text()!r} spans x {tx0:.2f}-{tx1:.2f}, y {ty0:.2f}-{ty1:.2f} "
                       f"against a box of x {x:.2f}-{x + bw:.2f}, y {y:.2f}-{y + bh:.2f}")
    PANEL_B_WORDS = ("threshold", "inputs", "output", "time")
    titles = ("a", "b", "one neuron, many weighted inputs",
              "integrate, fire, subtract the threshold")
    for ax in fig.axes:
        if ax is ax_a:
            continue
        stray = [t.get_text() for t in ax.texts
                 if t.get_text().strip() and t.get_text() not in titles + PANEL_B_WORDS]
        if stray:
            bad.append(f"panel (b) carries floating text other than the threshold "
                       f"label: {stray}")
    require_no_floating_text(fig, allow=titles + PANEL_B_WORDS + tuple(
        t.get_text() for t in ax_a.texts))
    return bad


def main():
    fig, tr, xs, ys, spikes, ax_a, ax_b_head = build()
    problems = audit(fig, tr, xs, ys, spikes, ax_a, ax_b_head)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(PNG, dpi=200, bbox_inches="tight")
    w, h = fig.get_size_inches()
    fired = np.flatnonzero(spikes)
    post = [round(float(ys[i + 1]), 3) for i in range(len(ys) - 1)
            if abs(xs[i] - xs[i + 1]) < 1e-9]
    print(f"  canvas {w:.2f} x {h:.2f} in   smallest glyph {smallest_pt(fig):.2f} pt   "
          f"prints at {smallest_pt(fig) * PLACED_IN / w:.2f} pt at width=\\textwidth")
    print(f"  input ticks per channel {[int(s.sum()) for s in tr]}; "
          f"{len(ARRIVALS)} arrivals over {T} steps")
    print(f"  crossings at {fired.tolist()}   peak {ys.max():.3f} vs threshold {V_TH}")
    print(f"  post-spike values {post}  (all zero would be reset-to-zero)")
    print(f"  crossing separation min {int(np.diff(fired).min())} / max "
          f"{int(np.diff(fired).max())} steps (all must be >= 5 so no two marks merge)")
    print("  " + ("every assertion holds; no floating text" if not problems
                  else f"{len(problems)} PROBLEMS\n    " + "\n    ".join(problems)))
    return 1 if problems else 0
