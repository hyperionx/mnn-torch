#!/usr/bin/env python3
"""One entry point, three profiles.

    python tools/reproduce.py              the archived figures and reported summaries
    python tools/reproduce.py reduced      the training pipeline, quickly, on small subsets
    python tools/reproduce.py published    the same pipeline at full scale

``archived`` (the default) regenerates every figure and every reported summary from the deposited
``data/*.npz`` archives. It trains nothing and needs no dataset. This is what reproduces the numbers
this package reports: if it fails, the archives and the code disagree.

``reduced`` runs the training pipeline on small subsets and finishes in about a minute. Nothing it
computes is reportable, because the subsets are a fraction of each split.

``published`` runs the same pipeline through the same drivers on the full splits, seed sets, epoch
budgets and evaluation grids. It is a fresh full-scale run, not a reconstruction of any past one.

Both training profiles need their inputs prepared first. The datasets are third-party and none of
them is distributed here, so nothing in this file reaches the network:

    python tools/prepare_data.py reduced        # or: published

builds them into ``~/.cache/mnn-torch`` from their own sources. See ``THIRD_PARTY_DATA.md``.

The two training profiles differ only in ``experiments/pipeline.py``'s :data:`SCALE`. There is no
third implementation anywhere.

No profile writes to ``data/``. ``archived`` draws the figures, into ``figures/``. The two training
profiles produce records, not figures, and write only under ``outputs/<profile>/``: the figure code
reads the deposited archives, so a figure rendered after a training run would not be that run's
result.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

def render_all(save=True):
    """Render every registered figure into ``figures/``. Returns ``({stem: ok}, target)``.

    Only ``archived`` calls this. Every figure is drawn from the deposited archives, so there is
    no such thing as a training run's version of one.
    """
    from plotting import retention, spiking, static
    from plotting.common import FIGURES, canonical_name, figure_dir
    mods = {"static": static, "retention": retention, "spiking": spiking}
    target = figure_dir()
    if save:
        target.mkdir(parents=True, exist_ok=True)
    got = {}
    for (mod, fn), stem in sorted(FIGURES.items()):
        try:
            # Inside the try, deliberately. A registered name whose producer is missing would
            # otherwise abort the whole run, so one unfinished figure would hide the state of
            # every other one.
            f = getattr(mods[mod], fn)
            fig = f()
            if canonical_name(f) != stem:
                raise AssertionError(f"{fn} resolves to {canonical_name(f)!r}, not {stem!r}")
            if save and fig is not None:
                fig.savefig(target / f"{stem}.pdf")
            got[stem] = True
        except Exception as exc:                                        # Noqa: BLE001
            print(f"    {stem:28} FAILED  {type(exc).__name__}: {str(exc)[:80]}")
            got[stem] = False
    return got, target


def summaries():
    """The reported summaries, computed from the archives by ``tools/quantities.py``."""
    import quantities

    q = quantities.values()
    pick = lambda pre, ends: {k[len(pre):]: v for k, v in q.items()             # Noqa: E731
                              if k.startswith(pre) and k.endswith(ends)}
    return {
        "static_final_accuracy": pick("static.final_accuracy.", ("ideal", "memristive_pf")),
        "homeostasis": {d: {"mean": q[f"static.homeostasis.{d}.mean"],
                            "ci95": [q[f"static.homeostasis.{d}.ci95_low"],
                                     q[f"static.homeostasis.{d}.ci95_high"]],
                            "n_positive": q[f"static.homeostasis.{d}.n_positive"]}
                        for d in sorted({k.split(".")[2] for k in q
                                         if k.startswith("static.homeostasis.")})},
        "substitution": pick("substitution.dmax_difference.", (".mean", ".n_negative")),
        "all_volatile": pick("all_volatile.", ("intact", "cleared_all", "probe_only")),
    }


def profile_archived(args):
    """Regenerate the figures and the reported summaries from ``data/``. No training."""
    print("  archived: the deposited archives only, and nothing is trained")
    got, target = render_all(save=args.save)
    print(f"    figures rendered {sum(got.values())}/{len(got)}"
          + (f" into {target.relative_to(ROOT)}/" if args.save else " (not saved)"))
    s = summaries()
    print(f"    static final accuracy: "
          + "  ".join(f"{k} {v:.2f}%" for k, v in sorted(s["static_final_accuracy"].items())))
    for d, v in sorted(s["homeostasis"].items()):
        print(f"    homeostasis {d:14} {v['mean']:+.3f} pp "
              f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  {v['n_positive']} seeds positive")
    return 0 if all(got.values()) else 1


def profile_training(args):
    """Run the pipeline at one scale. Both need ``tools/prepare_data.py`` to have run."""
    from experiments import pipeline as P

    cfg = P.SCALE[args.profile]
    print(f"  {args.profile}: the training pipeline on "
          + ("the prepared subsets -- NOT REPORTABLE" if not cfg["reportable"]
             else "the full splits, seeds, epochs and delay grids"))
    rows = P.run(args.profile, args.stages or None)
    for r in rows:
        state = "ok" if r.get("ran") else ("FAILED" if r.get("attempted", True) else "skipped")
        print(f"    {r['stage']:24} {state:7} {r.get('seconds', '')}")
        if not r.get("ran"):
            print(f"        {r.get('error') or r.get('reason', '')}")
    out = OUTPUTS / args.profile
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "pipeline.json"
    dest.write_text(json.dumps({"scale": args.profile,
                                "reportable": bool(cfg["reportable"]),
                                "stages": rows}, indent=1) + "\n")
    print(f"    wrote {dest.relative_to(ROOT)}")
    # No figures here. The figure code draws from the deposited archives, so rendering after a
    # training run would produce the archived pictures beside this run's numbers and invite the
    # reading that they came from it. The figures are `archived`'s output; this run's output is
    # the record above.
    return 0 if all(r.get("ran") for r in rows) else 1


PROFILES = {"archived": profile_archived,
            "reduced": profile_training,
            "published": profile_training}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profile", nargs="?", default="archived", choices=sorted(PROFILES))
    ap.add_argument("stages", nargs="*", default=None,
                    help="pipeline stages to run (reduced/published only; default: the pipeline)")
    ap.add_argument("--no-save", dest="save", action="store_false",
                    help="render the figures without writing them to figures/")
    a = ap.parse_args(argv)

    t0 = time.time()
    rc = PROFILES[a.profile](a)
    print(f"  {a.profile} finished in {time.time() - t0:.1f} s with status {rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
