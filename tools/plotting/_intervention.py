"""fig_intervention -- what the frozen all-layer networks need in order to classify after a delay.

The reading, in three columns:

  1. the intact network is far above chance and the fully cleared one is inside it;
  2. removing any single layer costs a large, resolved fraction of the accuracy;
  3. keeping any single layer recovers little of it.

A grid, not a row. The architectures have different layers, so architecture is a property of the
grid row, named once as that row's axis label, and each panel carries only short layer names in its
own gutter. In a one-row layout the label gutter is shared with the neighbouring panel, and long
labels spill into its data area.

Why three separate scales. Column 1 is an absolute accuracy. Column 2 is accuracy lost relative to
the intact network. Column 3 is accuracy recovered relative to the control in which the state was
never written. Three quantities against three references: on one axis equal lengths would mean
different things, and a single 0-100% axis compresses the left edge to the point of being
unreadable. Within a column the two rows share limits, so lengths are comparable where they
are commensurable and nowhere else.

One colour and no legend. Every mark in a panel is the same kind of thing, so hue would carry no
information; the column titles say what is measured and the row's axis label says whose network it
is.

Faint points are the individual networks, drawn because five is few enough that the spread should be
shown rather than summarised -- one sufficiency row is carried almost entirely by a single network,
which an interval alone would hide.

No data is recomputed: every value is read from the deposited per-seed records.
"""
from __future__ import annotations

import pathlib as _pathlib

_DATA = _pathlib.Path(__file__).resolve().parents[2] / "data"

import json
import sys
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "fig_intervention.pdf"



from mnn_torch import estimators as A                                          # Noqa: E402
from .common import (PALETTE, apply_style, house_grid,             # noqa: E402
                                require_plain_tick_labels, smallest_pt)

D = "4.0725"
#: Colours inherited from ``frozen_substitution_delay``, with its meanings, not just its hues.
#: There the measured device
#: kernel is PALETTE["device"], the comparator is PALETTE["exponential"], the no-state controls are
#: PALETTE["control"], the chance band is PALETTE["grid"] at alpha 0.55 and its bound is
#: PALETTE["guide"]. This figure has no comparator, so the exponential colour is deliberately unused
#: rather than borrowed for something else; every mark that quantifies what the measured volatile
#: state contributes is DEVICE, every mark for a condition holding no state is CONTROL, and chance is
#: drawn exactly as that figure draws it, and per-network points reuse its per-seed alpha of 0.32.
DEVICE = PALETTE["device"]
CONTROL = PALETTE["control"]
BAND = PALETTE["grid"]
GUIDE = PALETTE["guide"]
INK = PALETTE["ink"]
GREY = PALETTE["control"]
RULE = PALETTE["grid"]
SEED_ALPHA = 0.32

ARCHES = ("mcsnn", "msnn")
ROWLAB = {"mcsnn": "TemporalMCSNN", "msnn": "TemporalMSNN"}
#: Short, because these sit in each panel's own gutter. `fc1` names different layers in the two
#: architectures, so the implementation name is resolved before a reader ever sees it.
LAYER = {"mcsnn": {"conv1": "conv1", "conv2": "conv2", "fc1": "output"},
         "msnn": {"fc1": "hidden", "fc2": "output"}}
#: Short enough to fit the panel: each is about 1.9 in wide, and a descriptive label runs past its
#: own axes into the neighbouring column. What each quantity is referenced to belongs in the
#: caption; the axis only has to distinguish the three.
COLTITLE = ("accuracy after delay (%)",
            "loss when cleared (pp)",
            "gain kept alone (pp)")


def load(arch):
    """The five per-network records for one architecture, from the all-layer archive."""
    doc = json.loads((_DATA / "all_volatile.json").read_text())
    recs = [r for r in doc["records"]["nmnist_all_layer"] if r.get("arch") == arch]
    recs.sort(key=lambda r: r["seed"])
    if len(recs) != 5 or any(r.get("calibration_failed") for r in recs):
        raise SystemExit(f"{arch}: expected five complete networks in the all-layer archive, "
                         f"found {len(recs)}")
    return recs


def ci(vals):
    m, lo, hi = A.student_t_ci(list(vals))
    return m * 100.0, lo * 100.0, hi * 100.0


def strip(ax, y, vals, colour=None, *, spread=0.13):
    """Faint per-network points, then the mean and its 95% interval drawn over them."""
    colour = colour or DEVICE
    v = np.asarray(vals, float) * 100.0
    off = (np.arange(v.size) - (v.size - 1) / 2.0) * (2.0 * spread / max(v.size - 1, 1))
    ax.scatter(v, np.full(v.size, y) + off, s=6.5, color=colour, alpha=SEED_ALPHA,
               linewidths=0, zorder=2)
    m, lo, hi = ci(vals)
    ax.plot([lo, hi], [y, y], color=colour, lw=1.5, solid_capstyle="butt", zorder=3)
    ax.plot([m], [y], marker="o", ms=4.6, color=colour, mec="white", mew=0.4, zorder=4)


def finish(ax, labels, *, xlim, bottom, xlabel=None, ylabel=None):
    ys = list(range(len(labels)))[::-1]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.8, len(labels) - 0.2)
    ax.set_xlim(*xlim)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=5)
    if not bottom:
        ax.tick_params(axis="x", labelbottom=False)
    house_grid(ax)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ys


def build():
    apply_style()
    data = {a: load(a) for a in ARCHES}
    cp = data["mcsnn"][0]["cp95"] * 100.0
    floor = data["mcsnn"][0]["floor"] * 100.0

    def span(vals):
        lo, hi = min(vals + [0.0]), max(vals)
        m = 0.08 * (hi - lo)
        return lo - m, hi + m

    nec = [r["delta_necessity"][l] * 100.0 for a in ARCHES for r in data[a]
           for l in data[a][0]["layers"]]
    suf = [r["delta_sufficiency"][l] * 100.0 for a in ARCHES for r in data[a]
           for l in data[a][0]["layers"]]
    xlims = ((0.0, 100.0), span(nec), span(suf))

    fig = plt.figure(figsize=(7.18, 3.40))
    gs = fig.add_gridspec(2, 3, wspace=0.30, hspace=0.22,
                          left=0.140, right=0.995, top=0.915, bottom=0.140)
    axes = np.empty((2, 3), dtype=object)
    for i, arch in enumerate(ARCHES):
        recs, layers = data[arch], data[arch][0]["layers"]
        lab = [LAYER[arch][l] for l in layers]
        bottom = (i == len(ARCHES) - 1)

        ax = axes[i, 0] = fig.add_subplot(gs[i, 0])
        # The chance band exactly as ``frozen_substitution_delay`` draws it: grid fill,
        # guide-coloured bound
        ax.axvspan(0.0, cp, color=BAND, alpha=0.55, lw=0, zorder=0)
        ax.axvline(cp, color=GUIDE, lw=0.8, zorder=1)
        ax.plot([floor, floor], [-0.8, 1.2], color=GUIDE, lw=0.8, ls=(0, (2.4, 1.6)), zorder=1)
        ys = finish(ax, ["intact", "all cleared"], xlim=xlims[0], bottom=bottom,
                    xlabel=COLTITLE[0] if bottom else None, ylabel=ROWLAB[arch])
        strip(ax, ys[0], [r["accs"]["intact"][D] for r in recs], DEVICE)
        strip(ax, ys[1], [r["accs"]["cleared_all"][D] for r in recs], CONTROL)
        if i == 0:
            ax.annotate("chance", xy=(cp + 2.5, ys[1]), fontsize=6.6, color=GUIDE,
                        ha="left", va="center")

        for c, key in ((1, "delta_necessity"), (2, "delta_sufficiency")):
            ax = axes[i, c] = fig.add_subplot(gs[i, c])
            ax.axvline(0.0, color=RULE, lw=0.8, zorder=1)
            ys = finish(ax, lab, xlim=xlims[c], bottom=bottom,
                        xlabel=COLTITLE[c] if bottom else None)
            for y, l in zip(ys, layers):
                strip(ax, y, [r[key][l] for r in recs], DEVICE)

    for r, letters in enumerate(("abc", "def")):
        for c, letter in enumerate(letters):
            axes[r, c].set_title(letter, fontsize=8.6, loc="left", pad=3, color=INK,
                                 fontweight="bold")
    return fig, data, cp


def audit(fig, data, cp):
    """The three claims, checked against the plotted numbers before the file is written."""
    bad = []
    for arch, recs in data.items():
        if any(r["accs"]["cleared_all"][D] * 100.0 > cp for r in recs):
            bad.append(f"{arch}: a fully cleared network exceeds the chance bound")
        if not all(r["accs"]["intact"][D] * 100.0 > cp for r in recs):
            bad.append(f"{arch}: an intact network fails the chance bound")
        for l in recs[0]["layers"]:
            if not all(r["delta_necessity"][l] > 0 for r in recs):
                bad.append(f"{arch}: clearing {l} does not cost accuracy in every network")
            if max(r["accs"][f"only_{l}"][D] for r in recs) >= \
                    min(r["accs"]["intact"][D] for r in recs):
                bad.append(f"{arch}: keeping {l} alone reaches intact accuracy")
    for ax in fig.axes:
        require_plain_tick_labels(ax)
    return bad


def main():
    fig, data, cp = build()
    problems = audit(fig, data, cp)
    fig.savefig(OUT, bbox_inches="tight")
    w, h = fig.get_size_inches()
    print(f"  wrote {OUT.name}  canvas {w:.2f} x {h:.2f} in  smallest glyph "
          f"{smallest_pt(fig):.2f} pt")
    for arch, recs in data.items():
        print(f"  {arch}: intact {ci([r['accs']['intact'][D] for r in recs])[0]:.2f}%  "
              f"cleared {ci([r['accs']['cleared_all'][D] for r in recs])[0]:.2f}%  "
              f"layers {[LAYER[arch][l] for l in recs[0]['layers']]}")
    print("  " + ("all three claims verified against the plotted data" if not problems else
                  f"{len(problems)} PROBLEMS\n    " + "\n    ".join(problems)))
    return 1 if problems else 0
