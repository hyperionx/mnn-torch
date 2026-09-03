"""Hardware-aware training of both architectures, as one four-panel figure.

Test loss and test accuracy per epoch, ideal conductance against the measured Poole--Frenkel
response, for the dense and the convolutional network.

Why one figure and not two. This replaces two separately produced plots that were stacked
inside one float, which carried two panel (a)s and two panel (b)s and whose height was fixed by
images that could not be edited. All four panels are drawn here, lettered a-d once, at a canvas
whose height is chosen rather than inherited.

The input is the deposited history. The per-epoch histories are in ``data/static.npz`` as
``acc_hist`` and ``loss_hist`` on ``(arch, condition, seed, epoch)``; the sidecar carries the
configuration and the final-epoch means. Nothing is re-run to draw this.

Validation is against the sidecar, and it is a gate, not a report. ``data/static.json`` records
``final_epoch_mean`` for all four cells, and this producer refuses to draw unless the arrays
reproduce all four within ``FINAL_TOL``. The hazard is concrete: a 6,000-sample run exists with
the same schema whose fc|ideal ends at 87.99 rather than 94.94, and it would otherwise appear
under this figure without complaint. The deposited values are read from the sidecar rather than
copied into this file, so the gate cannot drift from the archive it guards.

Bands are one population standard deviation over the three seeds, which is what the caption
claims; ``numpy.std`` with ``ddof=0`` is the population form and is used deliberately.

Colour is the house palette, with the meanings the other figures use: the ideal arm is the
abstract comparator (``exponential``), the measured device response is ``device``. That is the
same pairing the substitution panels use, so one mapping carries across the set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from .common import (PALETTE, apply_style, house_grid,               # Noqa: E402
                     require_plain_tick_labels, smallest_pt)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"

OUT = None
PNG = None

#: The canvas is the placed width, so a document scales it 1:1 and printed type equals set type.
PLACED_IN = 437.46112 / 72.27
MIN_PRINTED_PT = 7.0

IDEAL = PALETTE["exponential"]
DEVICE = PALETTE["device"]

ARCHS = (("fc", "TemporalMSNN, dense"), ("conv", "TemporalMCSNN, convolutional"))
CONDS = (("ideal", "ideal conductance", IDEAL),
         ("memristive_pf", "memristive (Poole--Frenkel)", DEVICE))

#: Percentage points. The deposit is a mean over the same three seeds, so the tolerance only
#: absorbs rounding, never a different campaign.
FINAL_TOL = 0.05


def _archive():
    z = np.load(DATA / "static.npz", allow_pickle=False)
    return z, json.loads((DATA / "static.json").read_text())


def load(_unused=None):
    """The deposited histories, the sidecar config, and the deposited final-epoch means."""
    z, side = _archive()
    archs = [str(x) for x in z["archs"]]
    conds = [str(x) for x in z["conditions"]]
    series = {}
    for ai, a_ in enumerate(archs):
        for ci, c_ in enumerate(conds):
            series[f"{a_}|{c_}"] = {"acc_hist": np.asarray(z["acc_hist"][ai, ci], float),
                                    "loss_hist": np.asarray(z["loss_hist"][ai, ci], float)}
    return side["config"], series, dict(side["final_epoch_mean"])


def check_deposit(series, deposited):
    """Refuse any history whose final-epoch means are not the deposited ones."""
    bad = []
    for key, want in sorted(deposited.items()):
        got = float(series[key]["acc_hist"][:, -1].mean())
        if abs(got - want) > FINAL_TOL:
            bad.append(f"{key}: final-epoch mean {got:.2f}% against the deposited "
                       f"{want:.2f}% (tolerance {FINAL_TOL})")
    return bad


def band(ax, hist, colour, label):
    """Mean over seeds with a one-population-standard-deviation band."""
    ep = np.arange(1, hist.shape[1] + 1)
    m, sd = hist.mean(axis=0), hist.std(axis=0, ddof=0)
    ax.fill_between(ep, m - sd, m + sd, color=colour, alpha=0.20, linewidth=0, zorder=2)
    ax.plot(ep, m, color=colour, lw=1.4, marker="o", ms=2.6, mec="white", mew=0.35,
            zorder=3, label=label)
    return ep


def build():
    """The figure. Refuses to draw a history the archive does not vouch for."""
    _config, series, deposited = load()
    mismatch = check_deposit(series, deposited)
    if mismatch:
        raise AssertionError("this history is not the deposited run:\n    "
                             + "\n    ".join(mismatch))
    apply_style()
    fig = plt.figure(figsize=(PLACED_IN, 3.05))
    gs = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.34,
                          left=0.088, right=0.988, top=0.945, bottom=0.105)
    axes, letters = [], "abcd"
    for r, (arch, _arch_name) in enumerate(ARCHS):
        for c, (field, ylab) in enumerate((("loss_hist", "test loss"),
                                           ("acc_hist", "test accuracy (\\%)"))):
            ax = fig.add_subplot(gs[r, c]); axes.append(ax)
            for cond, cond_name, colour in CONDS:
                band(ax, series[f"{arch}|{cond}"][field], colour, cond_name)
            ax.set_xlim(0.6, 12.4)
            ax.set_xticks([1, 4, 8, 12])
            ax.set_ylabel(ylab)
            if r == len(ARCHS) - 1:
                ax.set_xlabel("epoch")
            else:
                ax.tick_params(axis="x", labelbottom=False)
            if field == "acc_hist":
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 25, 50, 75, 100])
            house_grid(ax)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    # One legend, placed where there is room rather than where it is tidy. Centred above the
    # panels it sat on the second panel's letter, because the letters occupy that band too;
    # moved inside the axes, the letters landed on the curves, since the accuracy panels are
    # full exactly where a letter goes. The loss panel's upper right is the one corner empty in
    # every seed -- loss falls monotonically -- so the legend goes there.
    axes[0].legend(loc="upper right", frameon=False, fontsize=7.4, handlelength=1.6,
                   labelspacing=0.3, borderaxespad=0.2)
    for ax, letter in zip(axes, letters):
        ax.text(-0.015, 1.02, letter, transform=ax.transAxes, fontsize=8.6,
                fontweight="bold", color=PALETTE["ink"], ha="right", va="bottom")
    return fig, axes, series, deposited


def audit(fig, axes, series, deposited):
    bad = list(check_deposit(series, deposited))
    for key, rec in series.items():
        for field in ("acc_hist", "loss_hist"):
            h = rec[field]
            if h.shape[0] != 3:
                bad.append(f"{key}|{field}: {h.shape[0]} seeds, not the three the caption "
                           f"claims")
            if h.shape[1] != 12:
                bad.append(f"{key}|{field}: {h.shape[1]} epochs, not twelve")
            if not np.isfinite(h).all():
                bad.append(f"{key}|{field} holds non-finite values")
    if len({t.get_text() for ax in axes for t in ax.texts}) != 4:
        bad.append("the four panel letters are not exactly a, b, c, d")
    w_in = float(fig.get_size_inches()[0])
    if abs(w_in - PLACED_IN) > 0.02:
        bad.append(f"canvas {w_in:.3f} in against a placed width of {PLACED_IN:.3f} in")
    printed = smallest_pt(fig) * PLACED_IN / w_in
    if printed < MIN_PRINTED_PT - 1e-9:
        bad.append(f"smallest glyph prints at {printed:.2f} pt, under {MIN_PRINTED_PT} pt")
    for ax in axes:
        require_plain_tick_labels(ax)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the source against the deposit and draw nothing")
    a = ap.parse_args(argv)
    config, series, deposited = load()
    print(f"  source {DATA / 'static.npz'}")
    print(f"  config epochs={config.get('epochs')} seeds={config.get('seeds')} "
          f"train_subset={config.get('train_subset')} test_subset={config.get('test_subset')}")
    print("  final-epoch mean accuracy, supplied against deposited:")
    for key, want in sorted(deposited.items()):
        got = float(series[key]["acc_hist"][:, -1].mean())
        print(f"    {key:24} {got:6.2f}%  vs {want:6.2f}%   "
              f"{'ok' if abs(got - want) <= FINAL_TOL else 'MISMATCH'}")
    mismatch = check_deposit(series, deposited)
    if mismatch:
        raise SystemExit("  REFUSING TO DRAW: this history is not the deposited run.\n    "
                         + "\n    ".join(mismatch))
    if a.dry_run:
        print("  --dry-run: validated, nothing drawn")
        return 0
    fig, axes, series, deposited = build()
    problems = audit(fig, axes, series, deposited)
    if problems:
        print(f"  {len(problems)} PROBLEMS\n    " + "\n    ".join(problems))
        return 1
    w, h = fig.get_size_inches()
    print(f"  drew the figure  canvas {w:.2f} x {h:.2f} in  smallest glyph "
          f"{smallest_pt(fig):.2f} pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
