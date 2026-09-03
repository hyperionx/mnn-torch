#!/usr/bin/env python3
"""The all-layer intervention table. No training.

Reductions of the deposited all-layer arrays at the reported delay: what each frozen network
scores intact, what it scores with every layer's state cleared and with the write skipped, and
what clearing one layer alone costs.

The distributed-use rule is applied here rather than assumed. A layer counts as contributing
only if clearing it alone costs accuracy in every network, the mean cost clears two percentage
points, and a 95 per cent Student-t interval over networks excludes zero. Reporting a mean
without the sign count would let one strongly affected network carry a layer that most networks
are indifferent to, which is the failure the every-network clause exists to prevent.

Both tie rules are reported. A conclusion that holds under the primary resolution but not under
the uniform expectation would be a property of how ties are broken rather than of the state, and
the only way to see that is to compute both.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mnn_torch import estimators as E                                    # Noqa: E402

DATA = ROOT / "data"
#: The rule the reading is quoted under, and the sensitivity it must survive.
PRIMARY, SENSITIVITY = "membrane", "uniform"
#: Distributed use: positive in every network, mean above this, interval clear of zero.
MIN_MEAN_PP = 2.0


def _archive():
    return (np.load(DATA / "all_volatile.npz", allow_pickle=False),
            json.loads((DATA / "all_volatile.json").read_text()))


def table(rule=PRIMARY):
    z, side = _archive()
    systems = [str(x) for x in z["systems"]]
    rules = [str(x) for x in z["rules"]]
    gcond = [str(x) for x in z["global_conditions"]]
    if rule not in rules:
        raise KeyError(f"{rule!r} is not a deposited rule {rules}")
    ri = rules.index(rule)
    reported = float(side["reported_delay_s"])
    # Absent is not the same as zero or as disagreeing. One cohort carries the primary rule
    # only in its per-seed curves; its uniform sensitivity was deposited as a separate replay.
    # Reducing that rule here would yield NaN, and NaN printed beside a real reading reads as
    # the two rules disagreeing. Systems without the rule are reported as not carrying it.
    have = side.get("rules_by_system", {})
    rows, absent = [], []
    for si, sy in enumerate(systems):
        if have and rule not in have.get(sy, []):
            absent.append(sy); continue
        delays = z["delays_s"][si]
        di = int(np.nanargmin(np.abs(delays - reported)))
        if abs(float(delays[di]) - reported) > 1e-6:
            raise AssertionError(
                f"{sy}: nearest delay to the reported {reported} s is {delays[di]}; the "
                f"reading is quoted at one delay and must be read at it")
        intact = z["acc_global"][si, ri, gcond.index("intact"), di]
        row = {"system": sy, "rule": rule, "delay_s": float(delays[di]),
               "intact": float(np.nanmean(intact)),
               "n_networks": int(np.isfinite(intact).sum()), "layers": []}
        for cn in ("cleared_all", "probe_only"):
            row[cn] = float(np.nanmean(z["acc_global"][si, ri, gcond.index(cn), di]))
        row["controls_identical"] = bool(np.allclose(
            z["acc_global"][si, ri, gcond.index("cleared_all"), di],
            z["acc_global"][si, ri, gcond.index("probe_only"), di], equal_nan=True))
        for li, ln in enumerate([str(x) for x in z["layer_names"][si]]):
            if not ln:
                continue
            delta = (intact - z["acc_layer"][si, ri, li, 0, di]) * 100.0
            good = np.isfinite(delta)
            m, lo, hi = E.student_t_ci(list(delta[good]))
            row["layers"].append({
                "layer": ln, "delta_pp_mean": float(m), "ci95": [float(lo), float(hi)],
                "n_positive": int((delta[good] > 0).sum()), "n": int(good.sum()),
                "contributes": bool((delta[good] > 0).all() and m > MIN_MEAN_PP and lo > 0)})
        row["n_contributing"] = sum(1 for L in row["layers"] if L["contributes"])
        row["distributed_use"] = row["n_contributing"] >= 2
        rows.append(row)
    return {"rule": rule, "reported_delay_s": reported,
            "systems_not_carrying_this_rule": absent,
            "criterion": {"positive_in_every_network": True, "min_mean_pp": MIN_MEAN_PP,
                          "interval_excludes_zero": True},
            "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)
    both = {}
    for rule in (PRIMARY, SENSITIVITY):
        t = both[rule] = table(rule)
        print(f"  {rule} rule, at {t['reported_delay_s']} s")
        for r in t["rows"]:
            print(f"    {r['system']:26} intact {100*r['intact']:5.1f}%  "
                  f"cleared {100*r['cleared_all']:5.1f}%  probe {100*r['probe_only']:5.1f}%  "
                  f"controls identical {r['controls_identical']}")
            for L in r["layers"]:
                mark = "contributes" if L["contributes"] else "-"
                print(f"        {L['layer']:7} {L['delta_pp_mean']:+6.2f} pp "
                      f"[{L['ci95'][0]:+6.2f}, {L['ci95'][1]:+6.2f}]  "
                      f"{L['n_positive']}/{L['n']}  {mark}")
            print(f"        -> {r['n_contributing']} contributing, "
                  f"distributed use {r['distributed_use']}")
    # Compare only where both rules exist; a system carrying one of them cannot disagree
    shared = {r["system"] for r in both[PRIMARY]["rows"]} & \
             {r["system"] for r in both[SENSITIVITY]["rows"]}
    by = {rl: {r["system"]: r["distributed_use"] for r in both[rl]["rows"]} for rl in both}
    agree = all(by[PRIMARY][s] == by[SENSITIVITY][s] for s in shared)
    print(f"  compared on the {len(shared)} systems carrying both rules: agree {agree}")
    for rl, t in both.items():
        if t["systems_not_carrying_this_rule"]:
            print(f"    {rl}: not carried by {t['systems_not_carrying_this_rule']} "
                  f"(deposited separately as a sensitivity replay)")
    if a.out:
        a.out.write_text(json.dumps(both, indent=1) + "\n")
        print(f"  wrote {a.out}")
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
