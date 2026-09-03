#!/usr/bin/env python3
"""The feasibility-only all-layer volatile breadth cohort: one declared seed per invocation.

The claim. "An all-layer volatile memristive SNN can be trained end to end and uses distributed
device state for delayed classification." Nothing here trains on a positive hold: the network is
trained at D = 0 with the measured KWW dynamics active, frozen, and only then asked to classify
after an input-free interval.

Why one seed per process. The seeds are independent, a single training is 20-60 minutes, and
five-way parallelism was measured at only 1.33x wall-clock cost, so sharding by seed is the whole
of the parallelisation strategy. `--verdict` then reads the deposited per-seed records and applies
the locked rule across the five networks; it trains nothing.

What is locked, and from where. `PROTOCOL` owns cap (600), patience (25), batch size, learning
rate and the delay grid, so a bare launch is correct and nothing is retyped here. The declared
seeds are 70-74 (convolutional) and 80-84 (dense), asserted rather than trusted. Calibration is
the 0.15 target on the first 512 training samples, tolerance 0.02, 12 iterations, and a seed that
misses tolerance is recorded as producing no endpoint -- never retried, never relaxed, never
replaced.

Two amendments are in force, both measured on the exploratory seed before any declared seed ran.

  1. The plateau test is above-chance accuracy, not the tie rate. netbench's `tie > 0.5` proxy
     mislabels the convolutional cell: on its frozen checkpoint the true class sits inside the tie
     on 71.1% of tied samples against the 27.7% expected if ties carried no information (mean
     multiplicity 2.77 over ten classes). Because its tie rate sits at 44-72% throughout its ramp,
     that proxy refused every new best after epoch 12 and patience expired at 38 with accuracy
     still climbing -- 41.41% recorded against 58.98% once the test was corrected. The
     all-one-class check is kept: a single-class predictor genuinely is degenerate.
  2. `R_0` IS not used; the gate is absolute. `R_0 = a_volatile/a_ideal` needs a
     paired non-volatile arm, and in an all-volatile network there is none: the probe frame is
     uniform and the trace is the only route by which `state_after_write` reaches the read, so
     zeroing the gains leaves a read-current spread across samples of exactly 0.000e+00 -- one
     distinct count-vector in 128 samples, measured on both architectures. `a_ideal` is therefore
     the majority-class rate and `R_0 >= 0.8` cannot fail. The gate is now `a(D=0) > CP95` on the
     validation split, which is the quantity `R_0` was standing in for.

The readout is the locked one everywhere. Integer spike counts over the twelve probe ticks, ties
resolved on the final output membrane among the tied classes only. Mean-then-argmax is not that
rule: the two differ by 2.5 pp on the exploratory convolutional cell, which is enough to move a
verdict, so `attribution_sweep.sweep` scores under the locked rule and nothing else.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import netbench as NB                                                        # Noqa: E402
import profile_matched as PM                                                 # Noqa: E402
from all_volatile_cohort import AllVolatileMCSNN, AllVolatileMSNN            # Noqa: E402
from attribution_sweep import (assert_cleared_all_matches_probe_only,        # Noqa: E402
                               conditions_for, delta_necessity,
                               delta_sufficiency, dmax_per_condition, sweep,
                               verdict)

#: Declared before any seed ran. Never extended, never replaced on failure.
SEEDS = {"mcsnn": (70, 71, 72, 73, 74), "msnn": (80, 81, 82, 83, 84)}
#: Where this writes, overridable. The published profile requires every record it produces to
#: land under ``outputs/published/`` so that a campaign cannot deposit into the working output
#: tree it was measured against. The default is unchanged, so a direct invocation behaves exactly
#: as before; the profile sets ``MNN_COHORT_OUT`` and the record goes where it says.
OUT = Path(os.environ.get("MNN_COHORT_OUT", ROOT / "outputs" / "breadth"))
CAL = dict(target=0.15, tol=0.02, max_iter=12, n_cal=512)
N_TRAIN = 10000          # The declared training-set size for the event-digit cohort
N_EVAL = 512             # Test samples scored per condition per delay

#: Which architecture each dataset admits. A 700-channel spoken-digit stream has no spatial
#: structure, so it can only be read densely; the two frame datasets carry a 2-D sensor and are
#: convolutional, and can also be read densely by flattening.
ARCH_FOR = {"nmnist": ("mcsnn", "msnn"), "shd": ("msnn",), "dvsgesture": ("mcsnn", "msnn")}


def train_size(dataset):
    """The declared training-set size for one dataset, from ``data/datasets.json``."""
    import json
    m = json.loads((ROOT / "data" / "datasets.json").read_text())["datasets"]
    return int(m[dataset]["split"]["train"]) if dataset in m else N_TRAIN


def build_args(arch, dataset="nmnist"):
    if arch not in ARCH_FOR[dataset]:
        raise SystemExit(f"{dataset} admits {ARCH_FOR[dataset]}, not {arch!r}: a dense-only "
                         f"stream cannot drive a convolutional stack")
    # --out is required by the parser and never written on this path; the record this driver
    # writes goes to OUT, which the caller controls.
    a = NB.parse_args(["--dataset", dataset, "--readout", "spiking",
                       "--out", str(OUT / "_unused.json")])
    for k, v in {**PM.PROTOCOL, "n_train": train_size(dataset)}.items():
        if hasattr(a, k):
            setattr(a, k, v)
    a.force_dense = (arch == "msnn")
    return a


def shapers(a, T, NAT):
    """`(prefix, index)` reshapers. The prefix form is what the calibrator and sweep expect."""
    if a.force_dense:
        return (lambda t, n: t[:, :n]), (lambda t, j: t[:, j])
    return ((lambda t, n: t[:, :n].reshape(T, n, *NAT)),
            (lambda t, j: t[:, j].reshape(T, len(j), *NAT)))


def val_stats(cell, xv, yv, ncls, shp, bs):
    """`(membrane CE, count-tie fraction, max predicted-class share, accuracy)` on the whole split.

    Accuracy is the selection metric, because it is what the cohort reports and because the
    membrane ce decouples from it here: the gradient runs through the output membrane while the
    decision is counts-then-membrane. Measured on the exploratory seed, CE bottoms at epoch 5
    (dense) and 12 (convolutional) while accuracy climbs for another 10 and 74 epochs
    respectively; selecting on ce cost the convolutional cell 23 pp.
    """
    lossf = torch.nn.CrossEntropyLoss()
    tot = nties = hit = n = 0
    hist = np.zeros(ncls, int)
    with torch.no_grad():
        for s in range(0, xv.shape[1], bs):
            m = min(bs, xv.shape[1] - s)
            outs, _ = cell.reads(cell.state_after_write(shp(xv[:, s:s + m], m)))
            cnt, mem = cell.spike_counts(outs)
            if not torch.isfinite(mem).all():
                return float("nan"), 1.0, 1.0, 0.0
            tot += float(lossf(mem, yv[s:s + m]).item()) * m
            top = cnt.max(1, keepdim=True).values
            nt = (cnt == top).sum(1)
            nties += int((nt > 1).sum())
            pred = mem.masked_fill(cnt < top, float("-inf")).argmax(1)
            hist += np.bincount(pred[nt == 1].numpy(), minlength=ncls)
            hit += int((pred == yv[s:s + m]).sum())
            n += m
    share = float(hist.max() / hist.sum()) if hist.sum() else 1.0
    return tot / n, nties / n, share, hit / n


def run_seed(arch, seed, cap=None, quiet=False, smoke=False, dataset="nmnist"):
    # A declared seed can only ever be written by a full run. A smoke test uses the spent
    # exploratory seed 0 and a `smoke_` filename, so a truncated record cannot be mistaken later
    # for a cohort endpoint -- deleting one by hand afterwards is exactly the kind of manual step
    # that gets forgotten.
    tag = f"{dataset}_{arch}"
    stem = f"smoke_{tag}_seed{seed}" if smoke else f"{tag}_seed{seed}"
    if smoke:
        if seed in SEEDS[arch]:
            raise SystemExit(f"--smoke must not touch declared seed {seed}; use seed 0")
    elif seed not in SEEDS[arch]:
        raise SystemExit(f"{seed} is not a declared {arch} seed {SEEDS[arch]}")
    torch.set_num_threads(1)
    a = build_args(arch, dataset)
    CAP, PAT, B = (cap or a.epochs), a.patience, a.bs
    d = NB.load_flat(a.dataset, a.n_train, a.n_test)
    T, N_IN, NCLS, NAT = d[4], d[5], d[6], d[7]
    xt, yt, xv, yv = NB.split_val(d[0], d[1], a.val_frac, seed)
    shp, shp_idx = shapers(a, T, NAT)
    LN = math.log(NCLS)
    vfloor, _ = NB.empirical_floor(yv, NCLS)
    VCP = float(NB.cp_upper(int(round(vfloor * len(yv))), len(yv)))
    tag = f"{arch}-s{seed}"
    say = (lambda *x: None) if quiet else (lambda *x: print(*x, flush=True))
    say(f"{tag} cap={CAP}{'' if CAP == a.epochs else ' (EXPLORATORY, locked ' + str(a.epochs) + ')'}"
        f" patience={PAT} bs={B} lr={a.lr} train={xt.shape[1]} val={xv.shape[1]} "
        f"val_chance={VCP * 100:.2f}%")

    Cell = AllVolatileMSNN if a.force_dense else AllVolatileMCSNN
    cell = Cell("kww", N_IN, NCLS, a, seed, delays=a.delays, nat=NAT)
    cell.set_probe_frame(shp(xt, min(B, int(xt.shape[1])))[0])   # same clamp as n_cal below

    t0 = time.time()
    # Clamped to what the split actually holds. The conv reshaper reshapes to the count it is
    # given, so asking for more calibration samples than exist is a shape error rather than a
    # short calibration -- and the dense reshaper, which only slices, hides it.
    n_cal = min(CAL["n_cal"], int(xt.shape[1]))
    rec = cell.calibrate_iterative(shp(xt, n_cal), target=CAL["target"],
                                   tol=CAL["tol"], max_iter=CAL["max_iter"])
    say(f"{tag} calib ({time.time() - t0:.0f}s): " + "  ".join(
        f"{r['layer']}={r['firing']:.4f}@{r['iterations']}it"
        f"{'' if r['in_tolerance'] else ' OUT'}" for r in rec))
    if not all(r["in_tolerance"] for r in rec):
        out = {"arch": arch, "seed": seed, "calibration_failed": True, "calib": rec,
               "endpoint": None}
        OUT.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(OUT / f"{stem}.json", "w"), indent=1)
        say(f"{tag} CALIBRATION FAILED -- recorded, no retry, no replacement")
        return out

    opt = torch.optim.Adam(cell.params, lr=a.lr)
    lossf = torch.nn.CrossEntropyLoss()
    gord = torch.Generator().manual_seed(seed + 909)
    Ntr = xt.shape[1]
    best, best_ep, bad, snap = -1.0, -1, 0, cell._snap()
    best_informative = stopped = False
    best_vloss = best_tie = float("nan")
    t0 = time.time()
    for ep in range(CAP):
        order = torch.randperm(Ntr, generator=gord)
        for i in range(0, Ntr, B):
            j = order[i:i + B]
            if len(j) < 2:
                continue
            opt.zero_grad()
            outs, _ = cell.reads(cell.state_after_write(shp_idx(xt, j)))
            _cnt, mem = cell.spike_counts(outs)
            loss = lossf(mem, yt[j])
            if not torch.isfinite(loss):
                say(f"{tag} NON-FINITE LOSS at epoch {ep} -- no endpoint")
                out = {"arch": arch, "seed": seed, "nan": True, "endpoint": None}
                OUT.mkdir(parents=True, exist_ok=True)
                json.dump(out, open(OUT / f"{stem}.json", "w"), indent=1)
                return out
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cell.params, 1.0)
            opt.step()

        v, tie, share, acc = val_stats(cell, xv, yv, NCLS, shp, B)
        degenerate = (share > 0.9) or (acc <= VCP)          # Amendment 1
        informative = math.isfinite(v) and v < LN - 0.02 and not degenerate
        if informative:
            best_informative = True
        if acc > best + 1e-9 and (informative or not best_informative):
            best, best_ep, bad, snap = acc, ep, 0, cell._snap()
            best_vloss, best_tie = v, tie
        else:
            bad += 1
        if ep % 10 == 0 or bad >= PAT:
            say(f"{tag} ep {ep:3d} acc {acc * 100:5.2f}% vloss {v:.4f} tie {tie * 100:4.1f}% "
                f"| best {best * 100:5.2f}%@{best_ep} bad {bad:2d} "
                f"{(time.time() - t0) / 60:5.1f}m")
        if bad >= PAT and best_informative:
            stopped = True
            break
    cell._restore(snap)                          # The validation optimum, not the last step
    converged = bool(stopped and best_informative)
    hit_cap = bool(ep + 1 >= CAP)
    say(f"{tag} TRAINED acc {best * 100:.2f}%@{best_ep} epochs_run {ep + 1} "
        f"hit_cap {hit_cap} converged {converged}")

    # ---- frozen from here: evaluation only -------------------------------------------------
    delays = sorted({float(x) for x in a.delays} | {float(PM.MEMORY_DELAY_S)})
    xte, yte = d[2][:, :N_EVAL], d[3][:N_EVAL]
    t0 = time.time()
    accs, floor, cp = sweep(cell, xte, yte, delays, NCLS, bs=B, shape=shp)
    mism = assert_cleared_all_matches_probe_only(accs, delays)
    D = float(PM.MEMORY_DELAY_S)
    out = {"arch": arch, "seed": seed, "calibration_failed": False, "calib": rec,
           "best_val_acc": best, "best_epoch": best_ep, "epochs_run": ep + 1,
           "hit_cap": hit_cap, "converged": converged, "vloss_at_best": best_vloss,
           "val_tie_at_best": best_tie, "val_chance_bound": VCP,
           "gate_absolute_above_chance": bool(best > VCP),      # Amendment 2, replaces R_0
           "delays": delays, "floor": floor, "cp95": cp,
           "accs": {c: {str(k): v for k, v in accs[c].items()} for c in accs},
           "dmax": dmax_per_condition(accs, delays, floor, cp, frac=a.dmax_frac),
           "delta_necessity": delta_necessity(accs, cell.LAYERS, D),
           "delta_sufficiency": delta_sufficiency(accs, cell.LAYERS, D),
           "cleared_all_vs_probe_only_mismatches": mism,
           "layers": list(cell.LAYERS), "verdict_delay": D, "sweep_seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f"{stem}.json", "w"), indent=1)
    torch.save({"params": [p.detach().clone() for p in cell.params],
                "net": cell.net.state_dict(), "cal": cell.cal, "calib": rec,
                "arch": arch, "seed": seed, "best_epoch": best_ep},
               OUT / f"{stem}.pt")
    say(f"{tag} SWEEP {time.time() - t0:.0f}s  cp95 {cp * 100:.2f}%  "
        f"intact(D=0) {accs['intact'][0.0] * 100:.2f}%  "
        f"intact(D={D}) {accs['intact'][D] * 100:.2f}%  "
        f"cleared_all {accs['cleared_all'][D] * 100:.2f}%  "
        f"probe_only {accs['probe_only'][D] * 100:.2f}%  "
        f"identity_mismatches {len(mism)}")
    say(f"{tag} delta_necessity@{D}s: " + "  ".join(
        f"{k}={v * 100:+.2f}pp" for k, v in out["delta_necessity"].items()))
    return out


def run_verdict(arch, dataset="nmnist"):
    """Apply the locked rule across the five networks of one dataset. Trains nothing."""
    a = build_args(arch, dataset)
    per_seed, missing, failed = {}, [], []
    for s in SEEDS[arch]:
        p = OUT / f"{dataset}_{arch}_seed{s}.json"
        if not p.exists():
            missing.append(s)
            continue
        r = json.load(open(p))
        if r.get("endpoint", "ok") is None or r.get("calibration_failed"):
            failed.append(s)
            continue
        per_seed[s] = {c: {float(k): v for k, v in r["accs"][c].items()} for c in r["accs"]}
    if missing:
        print(f"  MISSING seeds {missing} -- the verdict is not evaluated on a partial cohort")
        return None
    any_rec = json.load(open(OUT / f"{arch}_seed{SEEDS[arch][0]}.json"))
    v = verdict(per_seed, any_rec["layers"], float(PM.MEMORY_DELAY_S),
                any_rec["cp95"], any_rec["floor"])
    v["failed_seeds_recorded"] = failed
    v["n_declared"] = len(SEEDS[arch])
    print(f"\n  {arch}: {len(per_seed)}/{len(SEEDS[arch])} seeds with an endpoint"
          + (f", {failed} recorded as failed and NOT replaced" if failed else ""))
    for k, c in v["checks"].items():
        print(f"    [{'PASS' if c else 'FAIL'}] {k}")
    for n, r in v["per_layer"].items():
        dn = r["delta_necessity"]
        print(f"    {n:6} delta_necessity {dn['mean'] * 100:+6.2f}pp "
              f"[{dn['ci95'][0] * 100:+6.2f}, {dn['ci95'][1] * 100:+6.2f}] "
              f"{dn['n_positive']}/{len(per_seed)} positive  used={r['distributed_use']}")
    print(f"    contributing: {v['contributing']}\n    READING: {v['reading']}")
    json.dump(v, open(OUT / f"verdict_{arch}.json", "w"), indent=1)
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", choices=("mcsnn", "msnn"), required=True)
    ap.add_argument("--dataset", choices=tuple(ARCH_FOR), default="nmnist",
                    help="which event dataset to train on (default: nmnist)")
    ap.add_argument("--seed", type=int, help="one DECLARED seed; omit with --verdict")
    ap.add_argument("--cap", type=int, default=None,
                    help="declared exploratory budget; omit to use the locked PROTOCOL['epochs']")
    ap.add_argument("--verdict", action="store_true", help="reduce the deposited seeds only")
    ap.add_argument("--smoke", action="store_true",
                help="exploratory seed only; writes smoke_* and never a declared record")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if args.verdict:
        run_verdict(args.arch, args.dataset)
        return 0
    if args.seed is None:
        ap.error("--seed is required unless --verdict")
    run_seed(args.arch, args.seed, cap=args.cap, quiet=args.quiet, smoke=args.smoke,
             dataset=args.dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
