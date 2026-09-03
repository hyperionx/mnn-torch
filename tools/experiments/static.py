#!/usr/bin/env python3
"""Summaries of the static classification and homeostasis results. No training.

Both tables here are reductions of the deposited arrays. They exist so a notebook can display
the numbers without carrying the reduction inline, where it would be the only record of how a
mean was taken.

The two tables answer different questions and are summarised differently, on purpose.

``training`` is a comparison between an ideal control and the measured device response, over
three seeds. Three is too few for an interval, so the spread is quoted as the population
standard deviation across seeds and labelled as a spread. Anything narrower would imply a
precision the design cannot support.

``homeostasis`` is a paired difference: the regulariser on and off within the same seed. The
pairing is what makes an interval meaningful over twenty pairs, so that one is quoted with a
95 per cent Student-t interval and a sign count.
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


def _archive():
    return (np.load(DATA / "static.npz", allow_pickle=False),
            json.loads((DATA / "static.json").read_text()))


def training():
    """Per-architecture, per-condition accuracy and loss at the last epoch."""
    z, side = _archive()
    archs = [str(x) for x in z["archs"]]
    conds = [str(x) for x in z["conditions"]]
    rows = []
    for ai, a in enumerate(archs):
        for ci, c in enumerate(conds):
            acc = z["acc_hist"][ai, ci][:, -1]
            loss = z["loss_hist"][ai, ci][:, -1]
            recorded = side["final_epoch_mean"][f"{a}|{c}"]
            if abs(float(acc.mean()) - recorded) > 1e-9:
                raise AssertionError(
                    f"{a}|{c}: the arrays give {acc.mean()!r} at the last epoch but the "
                    f"archive records {recorded!r}")
            rows.append({"architecture": a, "condition": c, "n_seeds": int(acc.size),
                         "accuracy_mean": float(acc.mean()),
                         "accuracy_sd": float(acc.std(ddof=0)),
                         "loss_mean": float(loss.mean()),
                         "loss_sd": float(loss.std(ddof=0))})
    return {"epochs": int(side["config"]["epochs"]), "spread": "population sd across seeds",
            "split": "full" if side["config"]["train_subset"] is None else "subset",
            "rows": rows}


def homeostasis():
    """The paired regulariser difference, per dataset."""
    z, side = _archive()
    hcfg = side["homeostasis"]["config"]
    rows = []
    for i, d in enumerate([str(x) for x in z["homeo_datasets"]]):
        off, on = z["homeo_off"][i], z["homeo_on"][i]
        diff = on - off
        m, lo, hi = E.boot_mean_ci(list(diff), n_boot=hcfg["interval_n_boot"],
                                   seed=hcfg["interval_seed"])
        rows.append({"dataset": d, "n_pairs": int(diff.size),
                     "off_mean": float(off.mean()), "on_mean": float(on.mean()),
                     "difference_mean": float(m), "ci95": [float(lo), float(hi)],
                     "n_positive": int((diff > 0).sum())})
    return {"pairing": "regulariser on minus off, within seed",
            "interval": hcfg["interval"], "rows": rows}


#: The declared static protocol, exactly as the deposited archive records it. Read from the
#: archive rather than restated here, so a rerun cannot silently use a different budget than the
#: one the deposited result was measured under.
def declared_protocol():
    side = json.loads((DATA / "static.json").read_text())["config"]
    return {"epochs": int(side["epochs"]), "num_steps": int(side["num_steps"]),
            "batch_size": int(side["batch_size"]), "lr": float(side["lr"]),
            "seeds": tuple(side["seeds"]), "archs": tuple(side["archs"]),
            "train_subset": side["train_subset"], "test_subset": side["test_subset"]}


def deposited_device_params():
    """The fitted device, from the archive, in the 8-tuple the protocol runner expects.

    The runner would otherwise refit from the raw measurement file, which this release does not
    ship -- so the protocol could not run here at all. Handing it the deposited fit is not a
    workaround for that: it is the more faithful choice. Refitting could land on slightly
    different parameters than the ones the deposited results were measured under, and a rerun
    that trains against a different device is not a reproduction of anything.

    Order matters and is the runner's, not ours:
    ``(G_off, G_on, R, c, d_epsilon, pf_slopes, pf_intercepts, pf_covariance)``.
    """
    z = np.load(DATA / "device.npz", allow_pickle=False)
    return (float(z["conductance_off"]), float(z["conductance_on"]),
            np.asarray(z["siox_screened_R"]), np.asarray(z["siox_screened_c"]),
            np.asarray(z["siox_screened_d_epsilon"]), np.asarray(z["pf_slopes"]),
            np.asarray(z["pf_intercepts"]), np.asarray(z["pf_covariance"]))


def run(out_dir, *, fixtures=False, workers=1, threads=1, device="cpu"):
    """Run the static protocol. Writes under ``out_dir`` and nowhere else.

    ``fixtures`` runs the same code on the embedded thousand-sample splits instead of the full
    ones. That is the reduced profile: it exercises every path and reports nothing, because a
    fixture is not the split the result was measured on.
    """
    from mnn_torch import training as T
    p = declared_protocol()
    fx = None
    if fixtures:
        # The prepared subset, not a fraction of the real split: train_subset=1000 would still
        # need the whole dataset to subset from. Built by `tools/prepare_data.py reduced`.
        from mnn_torch import archives as _paths
        src = _paths.reduced_dir() / "mnist_images.npz"
        if not src.exists():
            raise SystemExit(
                f"the reduced mnist subset is not prepared: {src} does not exist. Build it with "
                f"`python tools/prepare_data.py reduced`; see THIRD_PARTY_DATA.md.")
        with np.load(src, allow_pickle=False) as z:
            fx = {"x": z["Xtr"], "y": z["ytr"]}
        p = dict(p, epochs=2)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = T.run_static_classification(
        epochs=p["epochs"], num_steps=p["num_steps"], batch_size=p["batch_size"],
        train_subset=p["train_subset"], test_subset=p["test_subset"], seeds=p["seeds"],
        archs=p["archs"], lr=p["lr"], device=device, workers=workers, threads=threads,
        dev_params=deposited_device_params(), fixture_arrays=fx, verbose=True)
    rec.setdefault("config", {})["reportable"] = not fixtures
    if fixtures:
        rec["config"]["why_not_reportable"] = (
            "computed on the embedded fixtures, which are a fraction of each split")
    dest = out_dir / "static_classification.json"
    dest.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)
    tr, ho = training(), homeostasis()
    print(f"  training, last of {tr['epochs']} epochs, {tr['split']} split")
    for r in tr["rows"]:
        print(f"    {r['architecture']:6} {r['condition']:16} "
              f"acc {r['accuracy_mean']:6.2f} +/- {r['accuracy_sd']:4.2f}   "
              f"loss {r['loss_mean']:5.3f} +/- {r['loss_sd']:5.3f}   n={r['n_seeds']}")
    print(f"  homeostasis, {ho['pairing']}")
    for r in ho["rows"]:
        print(f"    {r['dataset']:14} off {r['off_mean']:6.2f}  on {r['on_mean']:6.2f}  "
              f"diff {r['difference_mean']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  "
              f"{r['n_positive']}/{r['n_pairs']} positive")
    if a.out:
        a.out.write_text(json.dumps({"training": tr, "homeostasis": ho}, indent=1) + "\n")
        print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
