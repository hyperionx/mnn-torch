#!/usr/bin/env python3
"""Analyses of the deposited substitution curves. No training, no replay, no new measurement.

Both analyses here read the archived accuracy-against-delay curves and re-read the endpoint
under a different rule. Nothing is recomputed from a network, so they run in the archive
profile with no execution and no fixtures.

They run on the primary tie rule, and can also run on either of the others. The long-form record
carries one accuracy per row under the class-share rule only, so reading that alone would suggest
the primary rule exists as endpoints and nothing else. It does not: the per-architecture records
carry every rule at every delay, so the declared criterion here reproduces the reported endpoints
under the primary rule rather than the class-share one.

Why these two. A usable delay is not read off a curve directly: it is where the curve crosses
a criterion, and the criterion is itself derived from the curve's own zero-delay accuracy. Two
consequences follow, and each is a property of the estimator rather than of the device:

  ``criterion_sensitivity``   The criterion is a fraction of the way from the chance floor to
                              each arm's own ceiling. Vary that fraction and the endpoint moves
                              along the curve; because the two profiles cross once, far enough
                              movement puts the reading on the other side of the crossing and
                              the sign of the difference follows. This measures where that
                              happens rather than leaving the direction looking unconditional.

  ``common_threshold``        Because each arm's criterion uses its own ceiling, the two arms
                              are not read at the same accuracy. Reading both at one shared
                              absolute accuracy removes that asymmetry, and separates "the
                              measured relaxation reaches this accuracy sooner" from "the two
                              arms were compared at different accuracies".

Neither is the registered analysis. The declared reading is one criterion fraction on the
declared grid, and it stays that. These map how the reading responds when the rule that
produced it is varied, which is what makes the declared value interpretable rather than
arbitrary.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mnn_torch import estimators as E                                    # Noqa: E402

DATA = ROOT / "data"
#: The declared reading, for reference in both analyses.
DECLARED_FRACTION = 0.75
#: The reading the results are quoted under.
PRIMARY_RULE = "membrane"
#: Fractions the sensitivity sweeps. Spans well past the declared value in both directions so
#: the crossing is inside the swept range rather than at its edge.
FRACTIONS = tuple(round(x, 3) for x in np.arange(0.10, 0.96, 0.05))


def _curves(rule="membrane"):
    """Transient arms as (architecture, kernel) -> (delays, acc[delay, seed]), under ``rule``."""
    z = np.load(DATA / "substitution.npz", allow_pickle=False)
    side = json.loads((DATA / "substitution.json").read_text())
    arch = [str(x) for x in z["arm_architectures"]]
    kern = [str(x) for x in z["arm_kernels"]]
    rules = [str(x) for x in z["arm_rules"]]
    if rule not in rules:
        raise KeyError(f"{rule!r} is not one of the deposited tie rules {rules}")
    ri = rules.index(rule)
    delays = np.asarray(z["arm_delays_s"], dtype=float)
    out = {}
    for ai, a in enumerate(arch):
        for ki, k in enumerate(kern):
            block = z["arm_acc"][ai, ri, ki]                  # (delay, seed)
            if np.isfinite(block).any():
                out[(a, k)] = (delays, block)
    gates = side.get("gates", {})
    floor = _first_number(gates, ("floor", "empirical_floor"), 0.113)
    cp = _first_number(gates, ("cp95", "chance_bound"), 0.12531762480302394)
    comparator = side["primary_comparator"][arch[0]]
    return out, floor, cp, comparator, arch


def _first_number(d, names, default):
    """Pull a scalar the sidecar may record under any of several names."""
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in names and isinstance(v, (int, float)):
                    return float(v)
                r = walk(v)
                if r is not None:
                    return r
        return None
    got = walk(d)
    return default if got is None else got


def _endpoints(delays, block, floor, frac, cp):
    """Per-seed usable delay at one criterion fraction, censoring rather than extrapolating."""
    out = []
    for s in range(block.shape[1]):
        acc = block[:, s]
        ok = np.isfinite(acc)
        if ok.sum() < 2:
            out.append(np.nan); continue
        d, censored = E.dmax_interp(delays[ok], acc[ok], floor, frac, cp)
        out.append(np.nan if censored else float(d))
    return np.asarray(out, dtype=float)


def criterion_sensitivity():
    """Endpoint difference as a function of the criterion fraction, per architecture."""
    curves, floor, cp, comparator, arch = _curves(PRIMARY_RULE)
    rows = []
    for a in arch:
        if (a, "kww") not in curves or (a, comparator) not in curves:
            continue
        dk, bk = curves[(a, "kww")]
        dr, br = curves[(a, comparator)]
        for f in FRACTIONS:
            k = _endpoints(dk, bk, floor, f, cp)
            r = _endpoints(dr, br, floor, f, cp)
            diff = k - r
            good = np.isfinite(diff)
            if good.sum() < 2:
                rows.append({"architecture": a, "fraction": f, "n_resolved": int(good.sum()),
                             "mean": None, "ci95": None, "n_negative": None,
                             "note": "censored in too many networks to summarise"})
                continue
            m, lo, hi = E.student_t_ci(list(diff[good]))
            rows.append({"architecture": a, "fraction": f,
                         "n_resolved": int(good.sum()), "mean": float(m),
                         "ci95": [float(lo), float(hi)],
                         "n_negative": int((diff[good] < 0).sum())})
    return {"declared_fraction": DECLARED_FRACTION, "comparator": comparator,
            "floor": floor, "chance_bound": cp, "rows": rows}


def common_threshold():
    """Endpoint difference when both arms are read at one shared absolute accuracy."""
    curves, floor, cp, comparator, arch = _curves(PRIMARY_RULE)
    rows = []
    for a in arch:
        if (a, "kww") not in curves or (a, comparator) not in curves:
            continue
        dk, bk = curves[(a, "kww")]
        dr, br = curves[(a, comparator)]
        # Thresholds worth reading at: between the chance bound and the lower of the two
        # zero-delay ceilings, since above that one arm never reaches the level at all.
        ceil = min(float(np.nanmean(bk[0])), float(np.nanmean(br[0])))
        for thr in np.linspace(cp + 0.02, ceil - 0.02, 12):
            def cross(delays, block):
                out = []
                for s in range(block.shape[1]):
                    acc, ok = block[:, s], np.isfinite(block[:, s])
                    if ok.sum() < 2 or acc[ok][0] < thr:
                        out.append(np.nan); continue
                    d, y = delays[ok], acc[ok]
                    below = np.flatnonzero(y < thr)
                    if not below.size:
                        out.append(np.nan); continue      # Censored, not extrapolated
                    i = below[0]
                    if i == 0:
                        out.append(float(d[0])); continue
                    y0, y1, d0, d1 = y[i-1], y[i], d[i-1], d[i]
                    out.append(float(d0 + (y0 - thr) * (d1 - d0) / (y0 - y1)))
                return np.asarray(out, dtype=float)
            diff = cross(dk, bk) - cross(dr, br)
            good = np.isfinite(diff)
            if good.sum() < 2:
                continue
            m, lo, hi = E.student_t_ci(list(diff[good]))
            rows.append({"architecture": a, "threshold": float(thr),
                         "n_resolved": int(good.sum()), "mean": float(m),
                         "ci95": [float(lo), float(hi)],
                         "n_negative": int((diff[good] < 0).sum())})
    return {"comparator": comparator, "chance_bound": cp, "rows": rows,
            "note": "Both arms read at the same absolute accuracy, so neither is read at its "
                    "own ceiling-derived level."}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="write the two analyses as JSON here")
    a = ap.parse_args(argv)
    cs, ct = criterion_sensitivity(), common_threshold()

    print("  criterion sensitivity: endpoint difference against the criterion fraction")
    for arch in sorted({r["architecture"] for r in cs["rows"]}):
        rows = [r for r in cs["rows"] if r["architecture"] == arch and r["mean"] is not None]
        signs = {np.sign(r["mean"]) for r in rows}
        print(f"    {arch}: {len(rows)} fractions resolved, "
              f"{'sign changes within the swept range' if len(signs) > 1 else 'one sign throughout'}")
        for r in rows:
            mark = "  <- declared" if abs(r["fraction"] - DECLARED_FRACTION) < 1e-9 else ""
            print(f"      f={r['fraction']:.2f}  {r['mean']:+7.2f} s  "
                  f"[{r['ci95'][0]:+6.2f}, {r['ci95'][1]:+6.2f}]  "
                  f"{r['n_negative']}/{r['n_resolved']} negative{mark}")
    print("  common threshold: both arms read at one absolute accuracy")
    for arch in sorted({r["architecture"] for r in ct["rows"]}):
        rows = [r for r in ct["rows"] if r["architecture"] == arch]
        print(f"    {arch}: {len(rows)} thresholds resolved, "
              f"mean over thresholds {np.mean([r['mean'] for r in rows]):+.2f} s")
    if a.out:
        a.out.write_text(json.dumps({"criterion_sensitivity": cs,
                                     "common_threshold": ct}, indent=1) + "\n")
        print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
