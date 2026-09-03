#!/usr/bin/env python3
"""The training pipeline, at either of two scales.

``reduced`` runs it on the small subsets ``tools/prepare_data.py reduced`` builds, and finishes in
about a minute. ``published`` runs the same stages through the same drivers on the full splits, seed
sets, epoch budgets and evaluation grids. :data:`SCALE` is the only difference between them; no
stage switches implementation.

Every ``published`` setting is the recorded one, taken from ``data/static.json``'s two config
blocks, ``profile_matched.PROTOCOL``, and ``breadth_cohort.SEEDS`` -- that driver refuses a seed
outside the set it declares, so the seeds are read from it rather than repeated here.

``published`` is a fresh run. Its numbers are its own and will not equal the deposited ones;
reproducing those is ``archived``'s job.

Both scales hand every stage the deposited device fit. The alternative,
``precompute_device_params``, refits from a raw measurement file this package does not ship, and a
run that trains against a different device is not the same experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
ROOT = TOOLS.parent
DATA = ROOT / "data"

#: The only difference between the two profiles. Read by every stage below; nothing else varies.
#:
#: ``source`` says where a stage's inputs come from: ``reduced`` is the prepared subset directory,
#: ``datasets`` the full frame caches. Neither is distributed here; ``tools/prepare_data.py`` builds
#: them into ``~/.cache/mnn-torch``.
SCALE = {
    "reduced": {
        "source": "reduced",
        "reportable": False,
        "why_not_reportable": "the reduced subsets are a fraction of each split, and the epoch "
                              "budgets are too small to converge",
        # Two epochs, not one. With one epoch a stage can look healthy while never taking a second
        # optimiser step, and the homeostatic gate only engages once its window fills.
        "static": dict(epochs=2, num_steps=6, batch_size=32, seeds=(0,), conv1=4, conv2=8),
        "homeostasis": dict(epochs=2, num_steps=8, batch_size=32, lr=5e-4, seeds=(0,),
                            datasets=("mnist",)),
        "substitution": dict(epochs=1, n_train=60, n_test=40, delays="0,4", n_seeds=1),
        "all_volatile": dict(smoke=True, cap=1, seeds=(0,)),
    },
    "published": {
        "source": "datasets",
        "reportable": True,
        "why_not_reportable": None,
        # Data/static.json :: config
        "static": dict(epochs=12, num_steps=10, batch_size=64, seeds=(0, 1, 2),
                       conv1=12, conv2=64),
        # Data/static.json :: homeostasis.config
        "homeostasis": dict(epochs=6, num_steps=8, batch_size=64, lr=5e-4, seeds=tuple(range(20)),
                            datasets=("mnist", "fashion-mnist")),
        # profile_matched.protocol fills every unpassed flag, so passing none is the protocol.
        "substitution": dict(epochs=None, n_train=None, n_test=None, delays=None, n_seeds=5),
        # Seeds from the driver, not from here. ``breadth_cohort`` refuses a seed outside its
        # own declared set -- 70-74 for mcsnn, 80-84 for msnn -- so naming them twice is how
        # this stage becomes unrunnable. ``None`` means "whatever that driver declares".
        "all_volatile": dict(smoke=False, cap=None, seeds=None),
    },
}

#: The event datasets the stages below train on, and the architecture each admits. A 700-channel
#: spoken-digit stream has no spatial structure, so it can only be read densely; the two frame
#: datasets carry a 2-D sensor and are read convolutionally. Every pair below is a stage.
EVENT_WORK = {"nmnist": ("mcsnn", "msnn"), "shd": ("msnn",), "dvsgesture": ("mcsnn",)}

#: What the geometry gate must find when every stage runs.
TRAINS_ON = tuple(EVENT_WORK)

def _deposited_device():
    """The deposited device fit, importable whether this file is a module or a script."""
    try:
        from .static import deposited_device_params
    except ImportError:                                     # Executed as a script
        from static import deposited_device_params
    return deposited_device_params()


#: Where a reduced run finds its inputs. Built by ``tools/prepare_data.py reduced`` into
#: ``~/.cache/mnn-torch/reduced``; nothing here is distributed with this package.
def _reduced_root():
    from mnn_torch import archives as paths
    return paths.reduced_dir()


def _missing(what, path):
    return SystemExit(
        f"{what} is not prepared: {path} does not exist. The datasets it comes from are "
        f"third-party and are not distributed here -- build it with\n"
        f"    python tools/prepare_data.py reduced\n"
        f"which downloads them from their own sources. See THIRD_PARTY_DATA.md.")


def _reduced_images(dataset="mnist"):
    """``{train_x, train_y, test_x, test_y}`` for one image dataset, scaled to ``[0, 1]``."""
    src = _reduced_root() / f"{dataset}_images.npz"
    if not src.exists():
        raise _missing(f"the reduced {dataset} subset", src)
    with np.load(src, allow_pickle=False) as z:
        return {"train_x": z["Xtr"].astype("float32") / 255.0, "train_y": z["ytr"],
                "test_x": z["Xte"].astype("float32") / 255.0, "test_y": z["yte"]}


def _driver(argv, cache_root=None, timeout=None):
    """Run one of this package's drivers as its own process, and return its exit state.

    A subprocess because the driver owns its own argument parsing, which is what makes the same
    driver usable from a shell and from here. ``cache_root`` points it at a fixture cache when the
    scale is reduced and is omitted when it should resolve the real split.
    """
    env = dict(os.environ, MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(TOOLS)]))
    if cache_root is not None:
        env["MNN_DATA_CACHE"] = str(cache_root)
    r = subprocess.run([sys.executable, *argv], capture_output=True, text=True, env=env,
                       cwd=str(ROOT), timeout=timeout)
    if r.returncode != 0:
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        raise AssertionError(f"{pathlib.Path(argv[0]).name} exited {r.returncode}: {tail}")
    return r


# ---------------------------------------------------------------------------
# The stages. Each takes the scale config, returns one summary row.
# ---------------------------------------------------------------------------
def stage_static(cfg):
    """Static classification: both architectures, both conditions, every seed.

    Driver: :func:`mnn_torch.training.run_static_classification`.
    """
    from mnn_torch import training as T

    c = cfg["static"]
    base = dict(T.STATIC_BASE)
    base.update(conv1=c["conv1"], conv2=c["conv2"])
    if cfg["source"] == "reduced":
        im = _reduced_images("mnist")
        x = np.concatenate([im["train_x"], im["test_x"]])
        y = np.concatenate([im["train_y"], im["test_y"]])
        arrays, n_train, n_test = {"x": x, "y": y}, len(x), len(x)
    else:
        arrays, n_train, n_test = None, None, None
    t0 = time.time()
    out = T.run_static_classification(
        epochs=c["epochs"], num_steps=c["num_steps"], batch_size=c["batch_size"],
        train_subset=n_train, test_subset=n_test, seeds=tuple(c["seeds"]),
        archs=("fc", "conv"), conditions=("ideal", "memristive_pf"), base=base,
        dev_params=_deposited_device(), fixture_arrays=arrays,
        device="cpu", threads=1, workers=1, verbose=False)
    return {
        "stage": "static", "driver": "training.run_static_classification", "ran": True,
        "seconds": round(time.time() - t0, 1), "epochs": c["epochs"],
        "n_seeds": len(c["seeds"]),
        "final_accuracy": {f"{a}|{cond}": round(
            float(np.asarray(out[a][cond]["acc_hist"])[:, -1].mean()), 2)
            for a in ("fc", "conv") for cond in ("ideal", "memristive_pf")},
    }


def stage_homeostasis(cfg):
    """The paired regulariser-off/on benefit on a dense network.

    Driver: :func:`mnn_torch.training.run_dense_homeostasis`, at both scales -- it takes the
    fixture through to :func:`run_condition`, so the quick pass is the same code.

    The arms must differ. Below the homeostatic gate's window the two arms are the identical
    computation and return bit-identical accuracies, which reads as a measured null. This asserts
    they differ rather than reporting whatever comes back.
    """
    from mnn_torch import training as T

    c = cfg["homeostasis"]
    fixture = None
    if cfg["source"] == "reduced":
        fixture = _reduced_images("mnist")
    t0 = time.time()
    out = T.run_dense_homeostasis(
        epochs=c["epochs"], num_steps=c["num_steps"], batch_size=c["batch_size"], lr=c["lr"],
        train_subset=None, test_subset=None, datasets=tuple(c["datasets"]),
        seeds=tuple(c["seeds"]), prob=0.0, dev_params=_deposited_device(),
        device="cpu", threads=1, workers=1, fixture=fixture, verbose=False)
    per = {}
    for ds in c["datasets"]:
        blk = out[ds]
        if blk["off"] == blk["on"]:
            raise AssertionError(
                f"{ds}: the regulariser off and on returned identical accuracies {blk['off']}. "
                "The gate never engaged, so this run tested nothing: check that num_steps "
                "exceeds homeostasis_threshold.")
        per[ds] = {"benefit_pp": round(float(blk["benefit"]), 3),
                   "ci95": [round(float(v), 3) for v in blk["ci95"]],
                   "n_seeds": len(blk["seeds"])}
    return {"stage": "homeostasis", "driver": "training.run_dense_homeostasis", "ran": True,
            "seconds": round(time.time() - t0, 1), "epochs": c["epochs"], "per_dataset": per}


def stage_kernel_fit(cfg):
    """Refit the stretched exponential to the nine deposited relaxations.

    Driver: :func:`mnn_torch.volatile.fit_kww`, under the deposited fixed-floor convention.

    Scale-invariant, deliberately. This stage already runs on the real measurement -- there is no
    larger version of it -- so both profiles do the same work, and agreement with the deposited
    fit is what it establishes rather than a new number.
    """
    from mnn_torch.volatile import fit_kww

    with np.load(DATA / "device.npz", allow_pickle=False) as z:
        off, t, i = z["ito_trace_offsets"], z["ito_trace_t_flat"], z["ito_trace_i_flat"]
        runs = z["ito_trace_run"].copy()
        dep_tau = float(z["ito_registered_summary_tau"])
        dep_beta = float(z["ito_registered_summary_beta"])
    t0, taus, betas = time.time(), [], []
    for k in range(len(runs)):
        tt, ii = t[off[k]:off[k + 1]], i[off[k]:off[k + 1]]
        floor = float(np.median(ii[int(len(ii) * 0.9):]))
        params, _r2, _ok, _why, _pol = fit_kww(tt, ii, floor_fixed=floor)
        taus.append(float(params[1]))
        betas.append(float(params[2]))
    return {"stage": "kernel_fit", "driver": "volatile.fit_kww", "ran": True,
            "seconds": round(time.time() - t0, 1), "n_traces": int(len(runs)),
            "tau_mean": round(float(np.mean(taus)), 3),
            "beta_mean": round(float(np.mean(betas)), 4),
            "deposited_tau": round(dep_tau, 3), "deposited_beta": round(dep_beta, 4),
            "scale_invariant": "this stage runs on the real measurement at both scales"}


def stage_geometry(cfg):
    """The inputs this run will train on, against the geometry the registry declares.

    A gate, not a report. The temporal stages resolve their bins and frame shape from the
    registry, so an input that disagrees cannot drive them at all -- and it would fail later with
    a shape error whose cause is here. It refuses instead.
    """
    from mnn_torch.datasets import SPEC, load_arrays

    rows, bad = {}, []
    t0 = time.time()
    # Only the datasets THIS run's stages read. Checking all three would stop a run that never
    # touches the missing one, which is a gate blocking work it does not protect.
    for dataset in cfg.get("_datasets", TRAINS_ON):
        _name, T_, shape, _n_out, _kind = SPEC[dataset]
        want = (int(T_), *map(int, shape))
        root = str(_reduced_root()) if cfg["source"] == "reduced" else None
        where = "reduced subset" if cfg["source"] == "reduced" else "frame cache"
        try:
            xtr = load_arrays(dataset, data_root=root)[0]
        except FileNotFoundError:
            bad.append(f"{dataset}: no {where} found. These datasets are third-party and are "
                       f"not distributed here -- build it with `python tools/prepare_data.py "
                       f"{cfg['_profile']}`. See THIRD_PARTY_DATA.md.")
            continue
        got = tuple(int(v) for v in np.asarray(xtr).shape[1:])
        rows[dataset] = {where: list(got), "registry": list(want)}
        if got != want:
            bad.append(f"{dataset}: {where} {list(got)} against registry {list(want)}")
    if bad:
        raise AssertionError("the inputs cannot drive the temporal stages:\n    "
                             + "\n    ".join(bad))
    return {"stage": "geometry", "driver": "datasets registry check", "ran": True,
            "seconds": round(time.time() - t0, 1), "inputs": rows}


def stage_substitution(cfg, dataset="nmnist"):
    """The delay instrument: train, freeze, replay the frozen system under each kernel.

    Driver: ``tools/profile_matched.py``, at both scales. Every protocol flag it is not given
    comes from its own ``PROTOCOL``, so passing none at full scale is the declared protocol.

    The realised delay is the check worth having at reduced scale. It is a property of the
    protocol rather than of training, so even a one-epoch run must reproduce it: 4 s of requested
    hold has to come back as 4.0725 s. If the hold arithmetic drifts, this fails even though
    nothing converged.
    """
    c = cfg["substitution"]
    cache = _reduced_root() if cfg["source"] == "reduced" else None
    per_arch, t0 = {}, time.time()
    # Every architecture the dataset admits, each into its own record. The driver defaults to the
    # convolutional one, so leaving --arch off would run half the experiment and look like all.
    for arch in EVENT_WORK[dataset]:
        out = ROOT / "outputs" / cfg["_profile"] / f"substitution_{dataset}_{arch}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        argv = [str(TOOLS / "profile_matched.py"), "--arch", arch,
                "--dataset", dataset, "--readout", "spiking",
                "--arms", "kww,exp:23.4285", "--n-seeds", str(c["n_seeds"]),
                "--out", str(out.relative_to(ROOT))]
        for flag, key in (("--epochs", "epochs"), ("--n-train", "n_train"),
                          ("--n-test", "n_test"), ("--delays", "delays")):
            if c[key] is not None:
                argv += [flag, str(c[key])]
        _driver(argv, cache_root=cache, timeout=None)
        rec = json.loads(out.read_text())
        realised = [round(float(v), 4) for v in rec.get("delays_realised", [])]
        if 4.0725 not in realised and cfg["source"] == "reduced":
            raise AssertionError(
                f"{arch}: the 4 s hold realised as {realised}, not 4.0725 s; the hold "
                f"arithmetic has drifted and that is independent of training")
        per_arch[arch] = {"record": out.relative_to(ROOT).as_posix(),
                          "delays_realised": realised,
                          "realised_hold_matches_protocol": 4.0725 in realised,
                          "seed_status": [r.get("status")
                                          for r in rec.get("seed_records", [])]}
    return {"stage": f"substitution_{dataset}", "driver": "profile_matched.py", "ran": True,
            "dataset": dataset, "seconds": round(time.time() - t0, 1), "n_seeds": c["n_seeds"],
            "architectures": sorted(per_arch), "per_architecture": per_arch}


def stage_all_volatile(cfg, dataset="nmnist"):
    """Every synaptic layer volatile: calibrate, train, sweep the delay, clear layer by layer.

    Driver: ``tools/breadth_cohort.py``, at both scales.

    The clearing identity is the control, and it runs inside this stage rather than through a
    separate command. Clearing every layer's state must land exactly where probing with nothing
    written lands; the driver asserts it per delay and counts the mismatches, and that has to hold
    whether or not the network learned anything.
    """
    c = cfg["all_volatile"]
    cache = _reduced_root() if cfg["source"] == "reduced" else None
    rows, t0 = [], time.time()
    env_out = ROOT / "outputs" / cfg["_profile"] / "all_volatile"
    env_out.mkdir(parents=True, exist_ok=True)
    if c["seeds"] is None:
        import breadth_cohort as BC                       # Its own declared seeds, per arch
        seeds_for = lambda arch: BC.SEEDS[arch]           # Noqa: E731
    else:
        seeds_for = lambda _arch: c["seeds"]              # Noqa: E731
    for arch in EVENT_WORK[dataset]:
        for seed in seeds_for(arch):
            argv = [str(TOOLS / "breadth_cohort.py"), "--arch", arch,
                    "--dataset", dataset, "--seed", str(seed), "--quiet"]
            if c["smoke"]:
                argv.append("--smoke")
            if c["cap"] is not None:
                argv += ["--cap", str(c["cap"])]
            old = os.environ.get("MNN_COHORT_OUT")
            os.environ["MNN_COHORT_OUT"] = str(env_out)
            try:
                _driver(argv, cache_root=cache, timeout=None)
            finally:
                if old is None:
                    os.environ.pop("MNN_COHORT_OUT", None)
                else:
                    os.environ["MNN_COHORT_OUT"] = old
            stem = f"{'smoke_' if c['smoke'] else ''}{dataset}_{arch}_seed{seed}.json"
            rec = json.loads((env_out / stem).read_text())
            # A list of offending cells, not a count: reading it as a number turns the empty
            # list -- which is the passing case -- into a TypeError.
            mismatch = list(rec["cleared_all_vs_probe_only_mismatches"])
            if mismatch:
                raise AssertionError(
                    f"{arch} seed {seed}: clearing every layer disagreed with the probe-only "
                    f"control in {len(mismatch)} cells {mismatch[:3]}; without that identity "
                    f"the intervention bounds nothing")
            rows.append({"dataset": dataset, "arch": arch, "seed": int(seed),
                         "cp95": rec["cp95"],
                         "converged": rec["converged"],
                         "clearing_identity_holds": True,
                         "delta_necessity": {k: round(float(v), 4)
                                             for k, v in rec["delta_necessity"].items()}})
    return {"stage": f"all_volatile_{dataset}", "driver": "breadth_cohort.py", "ran": True,
            "dataset": dataset, "seconds": round(time.time() - t0, 1),
            "n_runs": len(rows), "runs": rows}


#: Stages that stop the run. ``geometry`` establishes that the inputs the later stages will train
#: on exist and have the shape the models are built against. A gate that is merely reported is not
#: a gate: with a missing cache, every training stage after it would start, burn hours, and fail
#: for a reason stated at the top of the log.
GATES = ("geometry",)

#: The pipeline, in order. Both profiles run exactly this list.
def _on(fn, dataset):
    """Bind one stage function to one dataset, so each pair is its own named stage."""
    return lambda cfg: fn(cfg, dataset)


STAGES = {
    "geometry": stage_geometry,
    "static": stage_static,
    "homeostasis": stage_homeostasis,
    "kernel_fit": stage_kernel_fit,
    **{f"substitution_{d}": _on(stage_substitution, d) for d in EVENT_WORK},
    **{f"all_volatile_{d}": _on(stage_all_volatile, d) for d in EVENT_WORK},
}

#: The datasets each experiment is deposited on, and therefore the stages a default run does.
#:
#: The substitution result is an N-MNIST one: ``data/substitution.json`` carries no dataset axis,
#: and its reportable cohorts are ``mcsnn|F`` and ``msnn|F``. Running it on SHD or DVS128 Gesture
#: reproduces nothing deposited, so those two pairs are off the default list. ``all_volatile`` is
#: deposited on all three -- its ``matched_v2`` cohort is the SHD and DVS128 Gesture pair -- so
#: every dataset stays.
#:
#: Both remain registered above and runnable by name:
#:
#:     python tools/reproduce.py reduced substitution_shd
DEFAULT_SUBSTITUTION = ("nmnist",)

#: The pipeline, in order, that both profiles run when no stage is named.
DEFAULT_STAGES = tuple(
    name for name in STAGES
    if not name.startswith("substitution_")
    or name.removeprefix("substitution_") in DEFAULT_SUBSTITUTION)


def run(profile, which=None):
    """Run the pipeline at one scale. Returns a list of stage summaries.

    An ordinary stage that raises is reported, not fatal: the run's job is to say which stages
    completed, and one broken stage must not hide the state of the others.

    A gate that raises stops the run. See :data:`GATES`. The remaining stages are returned marked
    as not attempted, so the summary still accounts for all of them.
    """
    if profile not in SCALE:
        raise SystemExit(f"unknown profile {profile!r}; have {sorted(SCALE)}")
    cfg = dict(SCALE[profile], _profile=profile)
    def stamp(rec):
        rec["scale"] = profile
        rec["reportable"] = bool(cfg["reportable"])
        if not cfg["reportable"]:
            rec["not_reportable_because"] = cfg["why_not_reportable"]
        return rec

    names = list(DEFAULT_STAGES) if which is None else list(which)
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; have {sorted(STAGES)}")
    # the gate checks the inputs these stages read, and no others
    cfg["_datasets"] = tuple(d for d in EVENT_WORK
                            if any(n.endswith(f"_{d}") for n in names)) or ()
    out = []
    for k, name in enumerate(names):
        t0 = time.time()
        try:
            rec = STAGES[name](cfg)
        except Exception as exc:                                        # Noqa: BLE001
            rec = {"stage": name, "ran": False, "seconds": round(time.time() - t0, 1),
                   "error": f"{type(exc).__name__}: {exc}"}
        rec.setdefault("attempted", True)
        out.append(stamp(rec))
        if not rec.get("ran") and name in GATES:
            for skipped in names[k + 1:]:
                out.append(stamp({"stage": skipped, "ran": False, "attempted": False,
                                  "seconds": 0.0,
                                  "reason": f"the {name} gate failed, so nothing was started"}))
            break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profile", choices=sorted(SCALE))
    off_by_default = " ".join(n for n in STAGES if n not in DEFAULT_STAGES)
    ap.add_argument("stages", nargs="*", default=None,
                    help=f"stages to run (default: {' '.join(DEFAULT_STAGES)}; "
                         f"also available: {off_by_default})")
    a = ap.parse_args(argv)
    rows = run(a.profile, a.stages or None)
    for r in rows:
        state = "ok" if r.get("ran") else ("FAILED" if r.get("attempted", True) else "skipped")
        print(f"  {r['stage']:24} {state:7} {r.get('seconds', '')}")
        if not r.get("ran"):
            print(f"      {r.get('error') or r.get('reason', '')}")
    ok = sum(1 for r in rows if r.get("ran"))
    print(f"  {ok}/{len(rows)} stages ran at {a.profile} scale")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
