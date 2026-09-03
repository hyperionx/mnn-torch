"""Training, configuration, and the fault-recovery sweep.

This module owns the compute for the static and homeostatic studies, beside
:mod:`mnn_torch.devices` and :mod:`mnn_torch.networks`, which own the device primitives. Nothing
here plots and nothing here writes a file: the reusable pieces take arguments and return
structures, and the callers decide where anything lands. ``torch`` is imported inside the
functions, so importing this module does not drag in the heavy tree.

Every protocol setting is required rather than defaulted on the study entry points. Defaults on a
callable that differ from defaults on a CLI are how a campaign silently runs a protocol nobody
chose.

The sweep
---------
A fully connected memristive spiking net (MSNN, 784->100->10) is trained on MNIST with the measured
SiOx Poole-Frenkel device prior. The device-failure probability ``p`` and the stuck-fault polarity
are swept:

  * stuck-on  : saturated synapses drive their postsynaptic line hyperactive, which is exactly what
                the firing-rate homeostatic regulariser suppresses, so recovery should be large.
  * stuck-off : dead synapses go silent, so the homeostat has nothing to act on. This is the
                mechanism-negative control, and little or no recovery is the expected result.

Every ``(polarity, p)`` cell trains two arms, homeostasis on and off, and reports the recovery gap
``homeo - no_homeo``. ``p = 0`` disables faults and is the clean ceiling: its "recovery" is the
generic-regularisation baseline that fault-driven recovery must rise above. The mechanism test
contrasts peak stuck-on recovery against stuck-off, with bootstrap intervals across seeds.
"""
from __future__ import annotations

import os
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import archives as paths

warnings.filterwarnings("ignore")

__all__ = [
    "make_config",
    "_make_config",
    "evaluate_snn",
    "train_snn",
    "run_condition",
    "precompute_device_params",
    "STATIC_BASE",
    "STATIC_CONDITIONS",
    "STATIC_ARCHS",
    "static_condition_config",
    "run_static_cell",
    "run_static_classification",
    "run_dense_homeostasis",
    "gate_homeostasis_sweep",
    "dose_response",
    "isolate_collapse",
    "main",
]


# ==========================================================================
# Config builders
#
# The three source scripts (gate_homeostasis_recovery, dose_response,
# isolate_collapse) each had a near-identical memristive-config builder. They
# are unified here into one ``make_config`` that preserves every key and value
# from all three, with the union of their optional knobs exposed as keyword
# arguments defaulted to each script's original value:
#
#   * ``prob`` -> disturbance_probability (all three).
#   * ``homeo`` -> homeostasis_dropout (all three).
#   * ``nonlinear`` -> PF (True) vs Ohmic (False) forward map. gate/dose used
#     True; isolate toggled it. Default True.
#   * ``disturb_mode`` -> "device_fixed" (gate default), "device" (dose/isolate),
#     or "fixed" (isolate). Default "device_fixed".
#   * ``stuck_polarity`` -> "on"/"off"/"split". gate swept it; dose/isolate never
#     set it (so it stayed the layer default). Default None => key omitted, which
#     reproduces dose/isolate exactly.
#   * ``disturb_conductance``: gate used ``prob > 0`` (p=0 truly disables the
#     path); dose used the explicit ``faulty`` flag; isolate hardwired True.
#     Default None => derive as ``prob > 0`` (the gate rule); pass an explicit
#     bool to reproduce dose (faulty) / isolate (True).
#   * ``homeostasis_r_th`` / ``homeostasis_n`` / ``homeostasis_threshold``:
#     Identical across all three (0.8 / 1.0 / 5); kept as defaults.
#   * ``pf_frozen_variability``: gate set it True (fixed-device reading); dose/
#     Isolate omitted it (layer default). Default None => omit unless requested.
# ==========================================================================
def make_config(dev_params, *, prob, homeo, nonlinear=True,
                disturb_mode="device_fixed", stuck_polarity=None,
                disturb_conductance=None, pf_frozen_variability=None,
                homeostasis_r_th=0.8, homeostasis_n=1.0, homeostasis_threshold=5):
    """Build a memristive config for a single training run.

    ``dev_params`` is the 8-tuple from :func:`precompute_device_params`
    ``(G_off, G_on, R, c, d_epsilon, pf_slopes, pf_intercepts, pf_covariance)``.

    See the module comment for how every key from the three original builders is
    preserved. When ``disturb_conductance is None`` the disturbance path is
    enabled iff ``prob > 0`` (the gate rule: ``prob == 0`` is a true clean
    ceiling, not the fault sampler run at probability 0).
    """
    G_off, G_on, R, c, d_eps, slopes, intercepts, cov = dev_params
    if disturb_conductance is None:
        disturb_conductance = prob > 0.0
    cfg = {
        "ideal": False,
        "k_V": 0.5,
        "G_off": float(G_off),
        "G_on": float(G_on),
        "R": R,
        "c": c,
        "d_epsilon": d_eps,
        # Poole-Frenkel nonlinear forward map (Eq. forward-g).
        "nonlinear": nonlinear,
        "pf_slopes": slopes,
        "pf_intercepts": intercepts,
        "pf_covariance": cov,
        "pf_stochastic": True,
        # Faults (swept).
        "disturb_conductance": disturb_conductance,
        "disturb_mode": disturb_mode,
        "disturbance_probability": float(prob),
        "disturbance_sigma_g": 0.5,
        # Homeostasis (sigmoidal firing-rate regulariser, Eq. homeo).
        "homeostasis_dropout": homeo,
        "homeostasis_mode": "regulariser",
        "homeostasis_r_th": homeostasis_r_th,
        "homeostasis_n": homeostasis_n,
        "homeostasis_threshold": homeostasis_threshold,
    }
    # Optional keys only added when set, so dose/isolate configs are reproduced
    # byte-for-byte (they never emitted these keys).
    if stuck_polarity is not None:
        cfg["disturbance_stuck_polarity"] = stuck_polarity
    if pf_frozen_variability is not None:
        cfg["pf_frozen_variability"] = pf_frozen_variability
    return cfg


def _make_config(dev_params, *, prob, homeo, disturb_mode="device_fixed",
                 stuck_polarity="split"):
    """Gate-sweep config builder (compat alias, exact keys of the original
    ``gate_homeostasis_recovery._make_config``).

    Sets ``pf_frozen_variability=True`` (the fixed-device reading, frozen PF
    residual) and threads ``stuck_polarity`` through -- i.e. the gate arm.
    """
    return make_config(dev_params, prob=prob, homeo=homeo, nonlinear=True,
                       disturb_mode=disturb_mode, stuck_polarity=stuck_polarity,
                       disturb_conductance=(prob > 0.0),
                       pf_frozen_variability=True)


# ==========================================================================
# Evaluate / train (shared by every arm)
# ==========================================================================
def _move_to_device(tensor, device):
    """Move a batch to ``device`` and use asynchronous copies for pinned cuda data."""
    device_type = getattr(device, "type", str(device).split(":", 1)[0])
    return tensor.to(device, non_blocking=(device_type == "cuda"))


def evaluate_snn(net, loader, device, *, return_predictions=False):
    """Rate-coded top-1 accuracy (%) of ``net`` on ``loader``.

    Prediction = argmax of the summed output spike train (rate code), matching
    the training loss. Flattens each input to ``(B, features)`` for the MSNN path.
    """
    import torch

    net.eval()
    correct = total = 0
    all_targets, all_predictions = [], []
    with torch.no_grad():
        for x, y in loader:
            x = _move_to_device(x.view(x.shape[0], -1), device)
            y = _move_to_device(y, device)
            spk, _ = net(x)
            pred = spk.sum(dim=0).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.shape[0]
            if return_predictions:
                all_targets.append(y.detach().cpu().numpy())
                all_predictions.append(pred.detach().cpu().numpy())
    accuracy = 100.0 * correct / total
    if return_predictions:
        return accuracy, np.concatenate(all_targets), np.concatenate(all_predictions)
    return accuracy


def train_snn(cfg, loaders, device, *, seed, epochs, num_steps, lr):
    """Train an MSNN(784->100->10) under ``cfg`` and return ``(final_acc, hist)``.

    ``hist`` is the per-epoch test accuracy list (as dose/isolate returned).
    Rate-coded cross-entropy on the summed output spikes; Adam optimiser.
    """
    import torch
    import torch.nn as nn

    from .networks import MSNN

    torch.manual_seed(seed)
    np.random.seed(seed)
    train_loader, test_loader = loaders
    net = MSNN(28 * 28, 100, 10, num_steps=num_steps, beta=0.95,
               memristive_config=cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    hist = []
    for _ in range(epochs):
        net.train()
        for x, y in train_loader:
            x = _move_to_device(x.view(x.shape[0], -1), device)
            y = _move_to_device(y, device)
            spk, _ = net(x)
            loss = loss_fn(spk.sum(dim=0), y)  # Rate-coded ce on summed spikes
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist.append(evaluate_snn(net, test_loader, device))
    return hist[-1], hist


# ==========================================================================
# Gate-sweep worker (picklable; imports torch lazily)
# ==========================================================================
def run_condition(job):
    """Train + evaluate one gate-sweep cell. Returns the ``job`` dict + ``acc``.

    Picklable entry point for the ProcessPool. ``job`` carries every scalar plus
    the precomputed device-parameter arrays, so no global state crosses the
    process boundary. Lifted verbatim from
    ``gate_homeostasis_recovery.run_condition`` (routed through this module's
    :func:`_make_config`, :func:`mnist_loaders`, :func:`evaluate_snn`).
    """
    import torch
    import torch.nn as nn

    from .datasets import mnist_loaders
    from .networks import MSNN

    if job["threads"]:
        torch.set_num_threads(job["threads"])
    device = torch.device(job["device"])

    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])

    cfg = _make_config(job["dev_params"], prob=job["prob"], homeo=job["homeo"],
                       disturb_mode=job["disturb_mode"],
                       stuck_polarity=job["stuck_polarity"])
    if job.get("fixture") is not None:
        from torch.utils.data import DataLoader, TensorDataset
        fx = job["fixture"]
        train_loader = DataLoader(
            TensorDataset(torch.as_tensor(fx["train_x"], dtype=torch.float32),
                          torch.as_tensor(fx["train_y"], dtype=torch.long)),
            batch_size=job["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(job["seed"]),
        )
        test_loader = DataLoader(
            TensorDataset(torch.as_tensor(fx["test_x"], dtype=torch.float32),
                          torch.as_tensor(fx["test_y"], dtype=torch.long)),
            batch_size=job["batch_size"], shuffle=False,
        )
    else:
        # ``dataset`` defaults to "mnist", so every pre-existing caller is
        # byte-identical; it exists so the dense homeostasis arm can also be run
        # on Fashion-MNIST without a second copy of this loop.
        train_loader, test_loader = mnist_loaders(
            job["data"], seed=job["seed"], batch_size=job["batch_size"],
            train_subset=job["train_subset"], test_subset=job["test_subset"],
            dataset=job.get("dataset", "mnist"))
    net = MSNN(28 * 28, 100, 10, num_steps=job["num_steps"], beta=0.95,
               memristive_config=cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=job["lr"])
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(job["epochs"]):
        net.train()
        for x, y in train_loader:
            x = _move_to_device(x.view(x.shape[0], -1), device)
            y = _move_to_device(y, device)
            spk, _ = net(x)
            loss = loss_fn(spk.sum(dim=0), y)  # Rate-coded ce on summed spikes
            opt.zero_grad()
            loss.backward()
            opt.step()
    job = dict(job)
    evaluated = evaluate_snn(
        net, test_loader, device,
        return_predictions=bool(job.get("return_predictions", False)),
    )
    if job.get("return_predictions", False):
        job["acc"], job["targets"], job["predictions"] = evaluated
    else:
        job["acc"] = evaluated
    return job


# ==========================================================================
# Device-parameter precompute (fit the SiOx prior once)
# ==========================================================================
def precompute_device_params(data_dir=None, k_V=0.5):
    """Fit the SiOx device parameters once; return the 8-tuple broadcast to workers.

    Reads the bundled multistate ``.mat`` via :func:`mnn_torch.archives.device_data_mat`
    (``data_dir`` overrides the directory), fits ``G_off/G_on`` and the
    Poole-Frenkel regression, and returns
    ``(G_off, G_on, R, c, d_epsilon, pf_slopes, pf_intercepts, pf_covariance)``.
    """
    from .devices import load_SiOx_multistate
    from .devices import compute_PooleFrenkel_parameters, compute_PooleFrenkel_regression_parameters

    if data_dir is None:
        mat = str(paths.device_data_mat())
    else:
        mat = os.path.join(str(data_dir), "SiO_x-multistate-data.mat")
    exp = load_SiOx_multistate(mat)
    # Reference conductance must be taken at the read voltage: see
    # Compute_PooleFrenkel_parameters. Extracting it at 0.1 V while reading at k_V=0.5 V
    # Inflated every layer output 3-9x and trained the network saturated.
    G_off, G_on, R, c, d_eps = compute_PooleFrenkel_parameters(exp, ref_voltage=0.1)
    slopes, intercepts, cov = compute_PooleFrenkel_regression_parameters(R, c, d_eps)
    return (G_off, G_on, R, c, d_eps, slopes, intercepts, cov)


# ==========================================================================
# Small helpers (git provenance, device pick, bootstrap CI)
# ==========================================================================
def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(paths.data_dir().parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def pick_device(requested):
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _boot_ci(vals, n_boot=10000, seed=0):
    """95% bootstrap CI of the mean (percentile method)."""
    vals = np.asarray(vals, dtype=float)
    if len(vals) < 2:
        v = float(vals.mean()) if len(vals) else float("nan")
        return v, v
    rng = np.random.default_rng(seed)
    boot = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)]
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ==========================================================================
# Gate-sweep core (serial, returns plain data -- for the in-kernel quick run)
# ==========================================================================
def gate_homeostasis_sweep(*, dev_params=None, data_dir=None, seeds=(0,),
                           probs=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
                           polarities=("on", "off"), disturb_mode="device_fixed",
                           epochs=4, num_steps=8, train_subset=6000,
                           test_subset=2000, batch_size=64, lr=5e-4,
                           device="cpu", threads=0, workers=1, verbose=True):
    """Run the homeostatic fault-recovery sweep and return the result grid dict.

    Serial by default (``workers=1``) so it is safe to call in a notebook kernel;
    ``workers>1`` fans the independent (seed x polarity x prob x arm) cells out
    over a :class:`ProcessPoolExecutor` of :func:`run_condition` workers.

    Returns a dict with the raw accuracy grids ``acc[f"{pol}|{arm}"] -> (n_seeds,
    n_probs)``, the per-cell recovery + bootstrap CIs, the fault-peak per
    polarity, and (when both ``on`` and ``off`` are swept) the mechanism-test
    contrast. No file I/O, no plotting -- :func:`main` handles persistence.
    """
    seeds = list(seeds)
    probs = list(probs)
    polarities = list(polarities)
    if dev_params is None:
        dev_params = precompute_device_params(data_dir)
    data = str(paths.data_dir()) if data_dir is None else str(data_dir)

    # ---- build the independent job list ----
    jobs = []
    for si, seed in enumerate(seeds):
        for pol in polarities:
            for pi, prob in enumerate(probs):
                for homeo in (False, True):
                    jobs.append(dict(
                        si=si, seed=seed, pi=pi, prob=prob, polarity=pol,
                        stuck_polarity=pol, homeo=homeo,
                        disturb_mode=disturb_mode,
                        epochs=epochs, num_steps=num_steps,
                        train_subset=train_subset, test_subset=test_subset,
                        batch_size=batch_size, lr=lr, data=data,
                        device=device, threads=threads,
                        dev_params=dev_params,
                    ))
    if verbose:
        print(f"{len(jobs)} independent conditions "
              f"({len(seeds)} seeds x {len(polarities)} polarities x "
              f"{len(probs)} probs x 2 arms)")

    # Results[(polarity, 'homeo'|'no')] -> (n_seeds, n_probs)
    acc = {}
    for pol in polarities:
        acc[(pol, "homeo")] = np.zeros((len(seeds), len(probs)))
        acc[(pol, "no")] = np.zeros((len(seeds), len(probs)))

    def store(done):
        arm = "homeo" if done["homeo"] else "no"
        acc[(done["polarity"], arm)][done["si"], done["pi"]] = done["acc"]
        if verbose:
            print(f"  done: seed{done['seed']} {done['polarity']:5s} "
                  f"p={done['prob']:.2f} {'homeo ' if done['homeo'] else 'nohomeo'} "
                  f"-> {done['acc']:.2f}%")

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_condition, j) for j in jobs]
            for fut in as_completed(futs):
                store(fut.result())
    else:
        for j in jobs:
            store(run_condition(j))

    # ---- summarise (recovery, per-cell CIs, fault-peak, mechanism test) ----
    probs_arr = np.asarray(probs, dtype=float)
    fault_j = [j for j, p in enumerate(probs) if p > 0.0]

    summary = {}
    for pol in polarities:
        nh, h = acc[(pol, "no")], acc[(pol, "homeo")]
        rec = h - nh
        cell = []
        for j, p in enumerate(probs):
            lo, hi = _boot_ci(rec[:, j], seed=j)
            cell.append(dict(p=p, no_homeo=float(nh[:, j].mean()),
                             homeo=float(h[:, j].mean()),
                             recovery=float(rec[:, j].mean()), ci_lo=lo, ci_hi=hi))
        peak = None
        if fault_j:
            jpk = max(fault_j, key=lambda j: rec[:, j].mean())
            plo, phi = _boot_ci(rec[:, jpk], seed=jpk)
            peak = dict(p=probs[jpk], recovery=float(rec[:, jpk].mean()),
                        ci_lo=plo, ci_hi=phi)
        base = float((h - nh)[:, 0].mean()) if probs_arr[0] == 0.0 else float("nan")
        summary[pol] = dict(cells=cell, peak=peak, ideal_effect=base)

    mechanism = None
    if "on" in polarities and "off" in polarities and fault_j:
        rec_on = acc[("on", "homeo")] - acc[("on", "no")]
        rec_off = acc[("off", "homeo")] - acc[("off", "no")]
        j_on = max(fault_j, key=lambda j: rec_on[:, j].mean())
        diff = rec_on[:, j_on] - rec_off[:, j_on]   # Paired by seed
        dlo, dhi = _boot_ci(diff, seed=99)
        if dlo > 0:
            verdict = "MECHANISM-SPECIFIC (on > off, CI excludes 0)"
        elif dhi < 0:
            verdict = "REVERSED (off > on, CI excludes 0) -- unexpected"
        else:
            verdict = "NOT separable (CI crosses 0; need more seeds)"
        mechanism = dict(p=probs[j_on], diff=float(diff.mean()),
                         ci_lo=dlo, ci_hi=dhi, verdict=verdict)

    return {
        "probs": probs, "polarities": polarities, "seeds": len(seeds),
        "seed_values": seeds, "epochs": epochs, "num_steps": num_steps,
        "disturb_mode": disturb_mode, "train_subset": train_subset,
        "test_subset": test_subset, "dataset": "mnist",
        "acc": {f"{pol}|{arm}": acc[(pol, arm)]
                for pol in polarities for arm in ("no", "homeo")},
        "summary": summary, "mechanism_test": mechanism,
    }


def _print_gate_summary(grid):
    """Human-readable dump of a :func:`gate_homeostasis_sweep` grid."""
    probs = grid["probs"]
    print(f"\n================ SWEEP SUMMARY (mean over {grid['seeds']} seed[s], "
          "95% bootstrap CI on recovery) ================")
    acc = grid["acc"]
    for pol in grid["polarities"]:
        nh = acc[f"{pol}|no"]
        h = acc[f"{pol}|homeo"]
        rec = (h - nh).mean(0)
        s = grid["summary"][pol]
        print(f"\n  --- stuck-{pol} ---")
        print(f"  {'p':>5}  {'no-homeo':>9}  {'homeo':>9}  {'recovery':>9}  {'95% CI':>16}")
        for cell in s["cells"]:
            print(f"  {cell['p']:5.2f}  {cell['no_homeo']:8.2f}%  {cell['homeo']:8.2f}%  "
                  f"{cell['recovery']:+8.2f}   [{cell['ci_lo']:+.2f},{cell['ci_hi']:+.2f}]")
        pk = s["peak"]
        if pk is not None:
            print(f"  ideal effect (p=0) = {s['ideal_effect']:+.2f} pp ; "
                  f"peak fault recovery = {pk['recovery']:+.2f} pp "
                  f"[{pk['ci_lo']:+.2f},{pk['ci_hi']:+.2f}] at p={pk['p']:.2f}")
    mt = grid["mechanism_test"]
    if mt is not None:
        print(f"\n  MECHANISM TEST @ p={mt['p']:.2f}: recovery(on)-recovery(off) = "
              f"{mt['diff']:+.2f} pp [{mt['ci_lo']:+.2f},{mt['ci_hi']:+.2f}] -> {mt['verdict']}")


# ==========================================================================
# Dose-response core (single fault rate; returns plain data)
# ==========================================================================
def dose_response(rate, *, dev_params=None, data_dir=None, seed=0, epochs=5,
                  num_steps=5, train_subset=4000, test_subset=1500,
                  batch_size=64, lr=5e-4, device=None, verbose=True):
    """Dose-response slice at one device-failure ``rate``; return the result dict.

    ``rate == 0`` produces the fault-rate-independent reference conditions
    (``ideal`` / ``ideal+homeo``); ``rate > 0`` measures ``faulty`` /
    ``faulty+homeo`` and their ``recovery`` gap. Uses ``disturb_mode="device"``
    (the dose-response setting) and the Poole-Frenkel forward map. No file I/O.
    """
    import torch

    if device is None:
        device = torch.device(pick_device("auto"))
    elif isinstance(device, str):
        device = torch.device(device)
    if dev_params is None:
        dev_params = precompute_device_params(data_dir)

    from .datasets import ensure_mnist, mnist_loaders
    data = ensure_mnist(data_dir)
    loaders = mnist_loaders(data, seed=seed, batch_size=batch_size,
                            train_subset=train_subset, test_subset=test_subset)

    out = {"rate": rate, "device": str(device), "epochs": epochs,
           "num_steps": num_steps, "train_subset": train_subset, "seed": seed}

    if rate == 0.0:
        arms = [("ideal", False), ("ideal+homeo", True)]
        faulty = False
    else:
        arms = [("faulty", False), ("faulty+homeo", True)]
        faulty = True
    for name, homeo in arms:
        cfg = make_config(dev_params, prob=rate, homeo=homeo, nonlinear=True,
                          disturb_mode="device", disturb_conductance=faulty)
        acc, hist = train_snn(cfg, loaders, device, seed=seed, epochs=epochs,
                              num_steps=num_steps, lr=lr)
        out[name] = acc
        out[name + "_hist"] = hist
        if verbose:
            print(f"[rate={rate}] {name:14s} {acc:.2f}%  "
                  f"hist={['%.1f' % a for a in hist]}", flush=True)
    if rate != 0.0:
        out["recovery"] = out["faulty+homeo"] - out["faulty"]
        if verbose:
            print(f"[rate={rate}] recovery = {out['recovery']:+.2f}%", flush=True)
    return out


# ==========================================================================
# Isolate-collapse core (one (map, mode) combination; returns plain data)
# ==========================================================================
def isolate_collapse(map, mode, *, dev_params=None, data_dir=None, rate=0.5,
                     seed=0, epochs=5, num_steps=5, train_subset=4000,
                     test_subset=1500, batch_size=64, lr=5e-4, device="cpu",
                     verbose=True):
    """Isolate the faulty-baseline collapse: one ``(map, mode)`` combination.

    ``map`` in {"pf", "ohmic"} toggles the forward map (Poole-Frenkel vs Ohmic
    ``I=V*G``); ``mode`` in {"device", "fixed"} toggles the disturbance sampler.
    Measures ``faulty`` / ``faulty+homeo`` at fixed ``rate`` and their
    ``recovery``. returns the result dict (no file I/O). CPU by default, matching
    the parallel-on-CPU dose sweep.
    """
    import torch

    device = torch.device(device) if isinstance(device, str) else device
    nonlinear = map == "pf"
    if dev_params is None:
        dev_params = precompute_device_params(data_dir)

    from .datasets import ensure_mnist, mnist_loaders
    data = ensure_mnist(data_dir)
    loaders = mnist_loaders(data, seed=seed, batch_size=batch_size,
                            train_subset=train_subset, test_subset=test_subset)

    out = {"map": map, "mode": mode, "rate": rate, "epochs": epochs,
           "num_steps": num_steps, "train_subset": train_subset, "seed": seed}
    for name, homeo in [("faulty", False), ("faulty+homeo", True)]:
        cfg = make_config(dev_params, prob=rate, homeo=homeo, nonlinear=nonlinear,
                          disturb_mode=mode, disturb_conductance=True)
        acc, hist = train_snn(cfg, loaders, device, seed=seed, epochs=epochs,
                              num_steps=num_steps, lr=lr)
        out[name] = acc
        out[name + "_hist"] = hist
        if verbose:
            print(f"[{map}/{mode}] {name:14s} {acc:.2f}%  "
                  f"hist={['%.1f' % a for a in hist]}", flush=True)
    out["recovery"] = out["faulty+homeo"] - out["faulty"]
    if verbose:
        print(f"[{map}/{mode}] recovery = {out['recovery']:+.2f}%", flush=True)
    return out


# ==========================================================================
# Static classification (MSNN / MCSNN x ideal / Poole-Frenkel)
#
# The producer of the deposited static archive, as a callable rather than as a
# notebook cell: the training loop, the config builder and the evaluation are the
# ones the archive was produced by, and they take explicit protocol arguments, a
# ``dataset`` axis, and a picklable worker so seeds can be run in parallel.
#
# Why this does not call make_config. The notebook's static config emits a
# strictly smaller key set than :func:`make_config`: no ``disturb_mode``, no
# ``disturbance_probability`` / ``disturbance_sigma_g``, and none of the four
# ``homeostasis_*`` keys. Those extra keys are very probably inert while
# ``disturb_conductance`` and ``homeostasis_dropout`` are both False -- but "very
# probably" is not a basis for regenerating a published archive, so the original
# builder is preserved and the two coexist deliberately.
#
# Why the loss differs from run_condition. Static sums cross-entropy over the
# membrane potential at every timestep; :func:`run_condition` takes one
# cross-entropy on the summed spike count. Both are inherited from their own
# source scripts and both are load-bearing for their own published numbers. Do
# not unify them.
# ==========================================================================

#: Architecture constants shared by every static condition.
STATIC_BASE = {
    "beta": 0.95, "lr": 5e-4, "num_hidden": 100,
    "conv_kernels": 5, "conv1": 12, "conv2": 64, "max_pooling": 2,
    "disturb_probability": 0.5, "disturb_sigma_g": 0.5,
}

#: The recorded static conditions, with the config each one selects.
STATIC_CONDITIONS = {
    "ideal": "ideal=True",
    "memristive_pf": "nonlinear Poole-Frenkel I-V with frozen device variability",
    "fault": "memristive_pf plus fixed conductance disturbance",
}

#: Architecture keys, as the archive schema spells them.
STATIC_ARCHS = ("fc", "conv")


def static_condition_config(condition, dev_params, base=None):
    """Memristive config for one static condition. Verbatim; see the block note."""
    base = STATIC_BASE if base is None else base
    if condition == "ideal":
        return {"ideal": True}
    G_off, G_on, R, c, d_eps, slopes, intercepts, cov = dev_params
    config = {
        "ideal": False, "k_V": 0.5, "G_off": float(G_off), "G_on": float(G_on),
        "R": R, "c": c, "d_epsilon": d_eps, "nonlinear": True,
        "pf_slopes": slopes, "pf_intercepts": intercepts, "pf_covariance": cov,
        "pf_stochastic": True, "pf_frozen_variability": True,
        "homeostasis_dropout": False,
    }
    if condition == "memristive_pf":
        config["disturb_conductance"] = False
    elif condition == "fault":
        config.update(disturb_conductance=True, disturb_mode="device_fixed",
                      disturbance_probability=base["disturb_probability"],
                      disturbance_sigma_g=base["disturb_sigma_g"])
    else:
        raise ValueError(f"unknown static condition {condition!r}; expected one "
                         f"of {sorted(STATIC_CONDITIONS)}")
    return config


def _build_static_net(arch, condition, dev_params, budget, device):
    from snntorch import surrogate

    from .networks import MCSNN, MSNN
    config = static_condition_config(condition, dev_params, budget)
    if arch == "fc":
        return MSNN(28 * 28, budget["num_hidden"], 10,
                    num_steps=budget["num_steps"], beta=budget["beta"],
                    memristive_config=config).to(device)
    if arch != "conv":
        raise ValueError(f"unknown arch {arch!r}; expected one of {STATIC_ARCHS}")
    return MCSNN(
        beta=budget["beta"], spike_grad=surrogate.fast_sigmoid(slope=25),
        num_steps=budget["num_steps"], batch_size=budget["batch_size"],
        num_kernels=budget["conv_kernels"], num_conv1=budget["conv1"],
        num_conv2=budget["conv2"], max_pooling=budget["max_pooling"],
        num_outputs=10, memristive_config=config,
    ).to(device)


def _static_forward(net, arch, images):
    """``(spikes, membrane)``. The dense arm flattens; the conv arm does not."""
    out = net(images.view(images.shape[0], -1)) if arch == "fc" else net(images)
    return out[0], out[1]


def _evaluate_static(net, arch, loader, device, loss_fn, num_steps):
    import torch
    net.eval()
    correct = total = batches = 0
    loss_sum = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images = _move_to_device(images, device)
            labels = _move_to_device(labels, device)
            spikes, membrane = _static_forward(net, arch, images)
            loss_sum += sum(loss_fn(membrane[t], labels)
                            for t in range(num_steps)).item()
            correct += (spikes.sum(0).argmax(1) == labels).sum().item()
            total += labels.shape[0]
            batches += 1
    return 100.0 * correct / total, loss_sum / batches


def _static_loaders(job, device):
    """Loaders for one static cell. The array path needs no dataset and is deterministic."""
    import torch
    seed, budget = job["seed"], job["budget"]
    if job.get("fixture_arrays") is not None:
        from torch.utils.data import DataLoader, TensorDataset
        fx = job["fixture_arrays"]
        ds = TensorDataset(torch.as_tensor(fx["x"], dtype=torch.float32),
                           torch.as_tensor(fx["y"], dtype=torch.long))
        return (DataLoader(ds, batch_size=budget["batch_size"], shuffle=True,
                           drop_last=True,
                           generator=torch.Generator().manual_seed(seed)),
                DataLoader(ds, batch_size=budget["batch_size"], shuffle=False,
                           drop_last=True))
    from .datasets import image_loaders
    return image_loaders(
        job["data_dir"], seed=seed, batch_size=budget["batch_size"],
        train_subset=budget["train_subset"], test_subset=budget["test_subset"],
        num_workers=0, pin_memory=(getattr(device, "type", "cpu") == "cuda"),
        dataset=job["dataset"])


def run_static_cell(job):
    """Train + evaluate one static cell. Picklable, for a ProcessPool.

    Returns ``job`` plus ``acc_hist`` and ``loss_hist``, one entry per epoch, so
    the caller can assemble the archive's ``(n_seeds, n_epochs)`` histories
    without this worker knowing the grid it belongs to.
    """
    import time

    import torch
    import torch.nn as nn

    t0 = time.time()
    if job.get("threads"):
        torch.set_num_threads(int(job["threads"]))
    device = torch.device(job["device"])
    budget = job["budget"]

    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    train_loader, test_loader = _static_loaders(job, device)
    net = _build_static_net(job["arch"], job["condition"], job["dev_params"],
                            budget, device)
    opt = torch.optim.Adam(net.parameters(), lr=budget["lr"])
    loss_fn = nn.CrossEntropyLoss()

    acc_hist, loss_hist = [], []
    for _ in range(int(budget["epochs"])):
        net.train()
        for images, labels in train_loader:
            images = _move_to_device(images, device)
            labels = _move_to_device(labels, device)
            _, membrane = _static_forward(net, job["arch"], images)
            # CE summed over the membrane trace, not on summed spikes -- see the
            # section note; this is what produced the recorded histories.
            loss = sum(loss_fn(membrane[t], labels)
                       for t in range(int(budget["num_steps"])))
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc, test_loss = _evaluate_static(net, job["arch"], test_loader, device,
                                          loss_fn, int(budget["num_steps"]))
        acc_hist.append(acc)
        loss_hist.append(test_loss)

    out = {k: v for k, v in job.items()
           if k not in ("dev_params", "fixture_arrays")}
    out.update(acc_hist=acc_hist, loss_hist=loss_hist,
               wall_seconds=time.time() - t0)
    return out


def _assemble_static(done, archs, conditions, seed_order):
    """Per-cell results -> the archive's ``(n_seeds, n_epochs)`` histories.

    Extracted so the missing-cell guard is reachable from a test. A dropped cell
    must raise: silently returning a short history would give the figure code a
    ragged array and the validator a wrong seed count, which is the failure mode
    that looks like a real result.
    """
    out = {}
    for a in archs:
        out[a] = {}
        for c in conditions:
            cells = {r["seed"]: r for r in done
                     if r["arch"] == a and r["condition"] == c}
            missing = [s for s in seed_order if s not in cells]
            if missing:
                raise RuntimeError(f"static {a}/{c}: no result for seeds {missing}")
            lengths = {len(cells[s]["acc_hist"]) for s in seed_order}
            if len(lengths) != 1:
                raise RuntimeError(
                    f"static {a}/{c}: seeds disagree on epoch count {sorted(lengths)}")
            out[a][c] = {
                "acc_hist": [cells[s]["acc_hist"] for s in seed_order],
                "loss_hist": [cells[s]["loss_hist"] for s in seed_order],
            }
    return out


def run_static_classification(*, epochs, num_steps, batch_size, train_subset,
                              test_subset, seeds=(0, 1, 2),
                              archs=STATIC_ARCHS,
                              conditions=("ideal", "memristive_pf"),
                              dataset="mnist", dev_params=None, data_dir=None,
                              device="cpu", lr=None, base=None, workers=1,
                              threads=0, fixture_arrays=None, verbose=True):
    """Static classification across ``archs`` x ``conditions`` x ``seeds``.

    Returns the recorded archive schema::

        {arch: {condition: {"acc_hist": [[...] * n_seeds],
                            "loss_hist": [[...] * n_seeds]}},
         "config": {...}, "wall_seconds": float}

    So the shipped validator and the figure code keep working unchanged.

    Every protocol setting is required, not defaulted: ``epochs``, ``num_steps``,
    ``batch_size``, ``train_subset`` and ``test_subset`` have no defaults on
    purpose. Defaults on a callable that differ from defaults on a CLI are
    exactly how a campaign silently runs a protocol nobody chose. Pass
    ``train_subset=None`` for the full split.
    """
    import time

    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    budget = dict(STATIC_BASE if base is None else base)
    if lr is not None:
        budget["lr"] = float(lr)
    budget.update(epochs=int(epochs), num_steps=int(num_steps),
                  batch_size=int(batch_size), train_subset=train_subset,
                  test_subset=test_subset)
    if dev_params is None:
        dev_params = precompute_device_params(data_dir)
    data_dir = str(paths.cache_dir() if data_dir is None else data_dir)

    jobs = [
        {"arch": a, "condition": c, "seed": int(s), "budget": budget,
         "dataset": dataset, "data_dir": data_dir, "device": device,
         "threads": threads, "dev_params": dev_params,
         "fixture_arrays": fixture_arrays}
        for a in archs for c in conditions for s in seeds
    ]
    if verbose:
        print(f"[static] {len(jobs)} cells: {list(archs)} x {list(conditions)} "
              f"x {len(list(seeds))} seeds, {budget['epochs']} epochs, "
              f"train_subset={budget['train_subset']}, device={device}, "
              f"workers={workers}", flush=True)

    if workers and int(workers) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers),
                                 mp_context=ctx) as pool:
            done = list(pool.map(run_static_cell, jobs))
    else:
        done = [run_static_cell(j) for j in jobs]

    seed_order = [int(s) for s in seeds]
    out = _assemble_static(done, archs, conditions, seed_order)
    out["config"] = {
        "seeds": seed_order, "archs": list(archs),
        "conditions": {c: STATIC_CONDITIONS[c] for c in conditions},
        "dataset": dataset, "device": device,
        **{k: budget[k] for k in (
            "epochs", "num_steps", "beta", "lr", "batch_size", "train_subset",
            "test_subset", "num_hidden", "conv_kernels", "conv1", "conv2",
            "max_pooling", "disturb_probability", "disturb_sigma_g")},
    }
    out["wall_seconds"] = time.time() - t0
    out["cell_wall_seconds"] = {
        f"{r['arch']}|{r['condition']}|{r['seed']}": r["wall_seconds"]
        for r in done
    }
    if verbose:
        print(f"[static] done in {out['wall_seconds'] / 60:.1f} min", flush=True)
    return out


# ==========================================================================
# Dense homeostasis benefit at zero fault probability
#
# This is the architecture-benefit arm, and it is a different measurement from
# :func:`gate_homeostasis_sweep`, whose axes are fault probability and stuck
# Polarity. Here the fault probability is pinned at zero -- so the disturbance
# path is genuinely disabled rather than sampled at p=0 -- and the only contrast
# is homeostasis off versus on, paired within seed.
#
# It routes through :func:`run_condition` deliberately, so the config path and
# the summed-spike loss are identical to the ones that produced the recorded
# Benefit. Nothing about the fit is re-implemented here; this function only
# builds the grid and pairs the arms.
# ==========================================================================
def run_dense_homeostasis(*, epochs, num_steps, batch_size, train_subset,
                          test_subset, datasets=("mnist", "fashion-mnist"),
                          seeds=range(20), prob=0.0, lr=5e-4,
                          dev_params=None, data_dir=None, device="cpu",
                          stuck_polarity=None, workers=1, threads=0,
                          fixture=None, verbose=True):
    """Paired homeostasis-off/on benefit on a dense MSNN, per dataset.

    Returns::

        {dataset: {"seeds": [...],
                   "off": [acc per seed], "on": [acc per seed],
                   "benefit": float, "ci95": [lo, hi],
                   "per_seed_benefit": [...]}} plus "config" and "wall_seconds"

    The interval is a percentile bootstrap over the paired per-seed differences,
    which is the same estimator the recorded benefit used. Protocol arguments are
    required rather than defaulted, for the reason given on
    :func:`run_static_classification`.

    ``fixture`` runs the same driver on arrays the caller supplies instead of a full split, which
    is how a quick pass and a full pass stay one code path rather than two. It is passed straight
    to :func:`run_condition` and is deliberately absent from the recorded config: what scale a run
    used belongs to the run's own summary, not to the protocol description.

    ``stuck_polarity`` defaults to ``None``, not to the gate sweep's ``"split"``.
    At ``prob == 0`` the disturbance path is disabled, so a stuck polarity is
    inert -- but passing one still writes ``disturbance_stuck_polarity`` into the
    config, and the config the deposited architecture-benefit result was produced
    under does not carry that key. ``None`` omits it, which makes this config
    byte-identical to that one (asserted in ``tests/test_producers.py``).
    """
    import time

    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    if dev_params is None:
        dev_params = precompute_device_params(data_dir)
    data_dir = str(paths.cache_dir() if data_dir is None else data_dir)
    seed_order = [int(s) for s in seeds]

    jobs = [
        {"dataset": ds, "seed": s, "homeo": homeo, "prob": float(prob),
         "disturb_mode": "device_fixed", "stuck_polarity": stuck_polarity,
         "epochs": int(epochs), "num_steps": int(num_steps),
         "batch_size": int(batch_size), "lr": float(lr),
         "train_subset": train_subset, "test_subset": test_subset,
         "data": data_dir, "device": device, "threads": threads,
         "dev_params": dev_params, "fixture": fixture}
        for ds in datasets for s in seed_order for homeo in (False, True)
    ]
    if verbose:
        print(f"[homeo] {len(jobs)} fits: {list(datasets)} x {len(seed_order)} "
              f"seeds x off/on, p={prob}, {epochs} epochs, "
              f"train_subset={train_subset}, device={device}, workers={workers}",
              flush=True)

    if workers and int(workers) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers),
                                 mp_context=ctx) as pool:
            done = list(pool.map(run_condition, jobs))
    else:
        done = [run_condition(j) for j in jobs]

    out = {}
    for ds in datasets:
        acc = {}
        for r in done:
            if r["dataset"] == ds:
                acc[(r["seed"], bool(r["homeo"]))] = float(r["acc"])
        missing = [(s, h) for s in seed_order for h in (False, True)
                   if (s, h) not in acc]
        if missing:
            raise RuntimeError(f"homeostasis {ds}: missing cells {missing}")
        off = [acc[(s, False)] for s in seed_order]
        on = [acc[(s, True)] for s in seed_order]
        diff = [b - a for a, b in zip(off, on)]
        lo, hi = _boot_ci(diff)
        out[ds] = {"seeds": seed_order, "off": off, "on": on,
                   "per_seed_benefit": diff,
                   "benefit": float(np.mean(diff)), "ci95": [lo, hi]}
        if verbose:
            print(f"[homeo] {ds}: benefit = {np.mean(diff):+.2f}% "
                  f"[{lo:+.2f}, {hi:+.2f}]", flush=True)
    out["config"] = {
        "datasets": list(datasets), "seeds": seed_order, "prob": float(prob),
        "epochs": int(epochs), "num_steps": int(num_steps),
        "batch_size": int(batch_size), "lr": float(lr),
        "train_subset": train_subset, "test_subset": test_subset,
        "device": device, "stuck_polarity": stuck_polarity,
        "arms": "homeostasis_dropout False vs True",
        "interval": "percentile bootstrap over paired per-seed differences",
    }
    out["wall_seconds"] = time.time() - t0
    return out


# ==========================================================================
# CLI drivers (argparse dispatch; result I/O routed through paths)
# ==========================================================================
def _gate_main(args):
    """Gate-sweep driver: quick in-kernel sweep, or the production spawn-Pool
    dataset-matrix sweep behind ``--full``. Writes the grid + summary via paths."""
    import json

    if args.full:
        # The spawn-Pool / dataset-matrix / MCSNN path lives in a dedicated function so
        # the heavy imports (spawn multiprocessing) stay out of the quick path.
        return _gate_full(args)

    # ---- quick, in-kernel-safe sweep (serial by default) ----
    workers = args.workers if args.workers and args.workers > 1 else 1
    device = "cpu" if workers > 1 else pick_device(args.device)

    from .datasets import ensure_mnist
    data = ensure_mnist()  # Download MNIST once into paths.data_dir()
    dev_params = precompute_device_params()
    print(f"[gate] SiOx fit: G_off={dev_params[0]:.3e} G_on={dev_params[1]:.3e} "
          f"slopes={np.round(dev_params[5], 3)}")

    # Deliberately tiny for a fast smoke run: few epochs, small subset, coarse
    # prob grid. Scale up with --full for the publication sweep.
    grid = gate_homeostasis_sweep(
        dev_params=dev_params, data_dir=data, seeds=(0,),
        probs=(0.0, 0.2, 0.4), polarities=("on", "off"),
        disturb_mode="device_fixed", epochs=1, num_steps=5,
        train_subset=512, test_subset=512, batch_size=64, lr=5e-4,
        device=device, threads=(2 if workers > 1 else 0), workers=workers)
    _print_gate_summary(grid)

    paths.save_result("gate_sweep_results.npy", grid)
    # Summary JSON + CSV mirror the production schema (under paths.results_dir()).
    _write_gate_outputs(grid, git_commit())
    print(f"\n[gate] wrote gate_sweep_results.npy + gate_sweep_summary.json + "
          f"gate_sweep_results.csv to {paths.results_dir()}")
    return grid


def _write_gate_outputs(grid, commit):
    """Persist a gate grid to CSV + JSON + .npy under ``paths.results_dir()``."""
    import csv
    import json

    rdir = paths.results_dir()
    # Summary JSON (per-polarity cells + mechanism test), production schema.
    summary = {}
    for pol in grid["polarities"]:
        summary[pol] = grid["summary"][pol]["cells"]
    if grid["mechanism_test"] is not None:
        mt = grid["mechanism_test"]
        summary["_mechanism_test"] = dict(p=mt["p"], diff=mt["diff"],
                                          ci_lo=mt["ci_lo"], ci_hi=mt["ci_hi"],
                                          verdict=mt["verdict"])
    with open(rdir / "gate_sweep_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Long-format CSV (one row per polarity x seed x prob), provenance columns.
    acc = grid["acc"]
    seeds = grid["seed_values"]
    rows = []
    for pol in grid["polarities"]:
        nh_grid = acc[f"{pol}|no"]
        h_grid = acc[f"{pol}|homeo"]
        for si, seed in enumerate(seeds):
            for pi, prob in enumerate(grid["probs"]):
                nh = nh_grid[si, pi]
                h = h_grid[si, pi]
                rows.append([commit, seed, grid["epochs"], grid["num_steps"],
                             grid["train_subset"], grid["disturb_mode"], pol,
                             f"{prob:.3f}", f"{nh:.2f}", f"{h:.2f}", f"{h - nh:.2f}"])
    out_csv = rdir / "gate_sweep_results.csv"
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["commit", "seed", "epochs", "num_steps", "train_subset",
                        "disturb_mode", "stuck_polarity", "prob",
                        "no_homeo", "homeo", "recovery"])
        w.writerows(rows)


def _gate_full(args):
    """Production gate sweep: spawn-Pool, multi-seed, publication grid.

    The full fan-out -- many seeds x fault grid x polarity x arm, bootstrap CIs and the
    mechanism test -- over this module's picklable :func:`run_condition` worker on a
    ProcessPool. Writes gate_sweep.npy +
    gate_sweep_summary.json + gate_sweep_results.csv via paths.
    """
    workers = args.workers if args.workers and args.workers > 0 else max(
        1, (os.cpu_count() or 4) - 2)
    device = "cpu" if workers > 1 else pick_device(args.device)

    from .datasets import ensure_mnist
    data = ensure_mnist()
    dev_params = precompute_device_params()
    print(f"[gate] SiOx fit: G_off={dev_params[0]:.3e} G_on={dev_params[1]:.3e} "
          f"slopes={np.round(dev_params[5], 3)}")
    print(f"[gate] FULL sweep: seeds={args.seeds} probs={args.probs} "
          f"polarity={args.polarity} workers={workers} device={device}")

    grid = gate_homeostasis_sweep(
        dev_params=dev_params, data_dir=data, seeds=tuple(range(args.seeds)),
        probs=tuple(args.probs), polarities=tuple(args.polarity),
        disturb_mode=args.disturb_mode, epochs=args.epochs,
        num_steps=args.num_steps, train_subset=args.train_subset,
        test_subset=args.test_subset, batch_size=args.batch_size, lr=args.lr,
        device=device, threads=(args.threads if workers > 1 else 0),
        workers=workers)
    _print_gate_summary(grid)
    paths.save_result("gate_sweep.npy", grid)
    _write_gate_outputs(grid, git_commit())
    print(f"\n[gate] wrote gate_sweep.npy + gate_sweep_summary.json + "
          f"gate_sweep_results.csv to {paths.results_dir()}")
    return grid


def _dose_main(args):
    """Dose-response driver: one rate per invocation, JSON per rate under
    data/results/dose/<rate>.json."""
    import json

    from .datasets import ensure_mnist
    ensure_mnist()
    dev_params = precompute_device_params()

    # --quick shrinks the training budget; --full uses the original defaults.
    if args.quick and not args.full:
        kw = dict(epochs=1, num_steps=5, train_subset=512, test_subset=512)
    else:
        kw = dict(epochs=5, num_steps=5, train_subset=4000, test_subset=1500)
    out = dose_response(args.rate, dev_params=dev_params, seed=args.seed,
                        device=("cpu" if args.cpu else None), **kw)

    dose_dir = paths.results_dir() / "dose"
    dose_dir.mkdir(parents=True, exist_ok=True)
    fn = dose_dir / f"rate_{args.rate:.2f}.json"
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}", flush=True)
    return out


def _isolate_main(args):
    """Isolate-collapse driver: one (map, mode) per invocation, JSON under
    data/results/isolate/<map>_<mode>.json."""
    import json

    from .datasets import ensure_mnist
    ensure_mnist()
    dev_params = precompute_device_params()

    if args.quick and not args.full:
        kw = dict(epochs=1, num_steps=5, train_subset=512, test_subset=512)
    else:
        kw = dict(epochs=5, num_steps=5, train_subset=4000, test_subset=1500)
    out = isolate_collapse(args.map, args.mode, dev_params=dev_params,
                           rate=args.rate, seed=args.seed, device="cpu", **kw)

    iso_dir = paths.results_dir() / "isolate"
    iso_dir.mkdir(parents=True, exist_ok=True)
    fn = iso_dir / f"{args.map}_{args.mode}.json"
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}", flush=True)
    return out


def main(argv=None):
    """Full-scale reproduction CLI for the training/homeostasis studies.

    ``python -m mnn_torch.training --gate  [--quick|--full] [--workers N]``
    ``python -m mnn_torch.training --dose  --rate R [--quick|--full]``
    ``python -m mnn_torch.training --isolate --map pf --mode device [--quick|--full]``

    ``--quick`` runs a tiny in-kernel-safe version; ``--full`` runs the published
    scale (spawn Pool / multi-seed for --gate). Results are written under
    ``paths.results_dir()`` regardless of cwd.
    """
    import argparse

    ap = argparse.ArgumentParser(description="mnn-torch training / homeostasis studies")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--gate", action="store_true",
                     help="homeostatic fault-recovery sweep (default)")
    grp.add_argument("--dose", action="store_true",
                     help="dose-response slice at a single --rate")
    grp.add_argument("--isolate", action="store_true",
                     help="isolate the collapse: one --map/--mode combination")

    ap.add_argument("--quick", action="store_true",
                    help="tiny in-kernel-safe run (default if neither --quick/--full)")
    ap.add_argument("--full", action="store_true",
                    help="published-scale run (spawn Pool / multi-seed for --gate)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel worker processes (gate; 1 = serial/in-kernel)")
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")

    # Gate (full) grid knobs -- mirror entry_gate_sweep defaults.
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--probs", type=float, nargs="+",
                    default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--polarity", nargs="+", default=["on", "off"],
                    choices=["on", "off", "split"])
    ap.add_argument("--disturb-mode", default="device_fixed",
                    choices=["device_fixed", "device", "fixed"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--num-steps", type=int, default=8)
    ap.add_argument("--train-subset", type=int, default=60000)
    ap.add_argument("--test-subset", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--threads", type=int, default=2,
                    help="torch threads per worker (gate CPU pool path)")

    # Dose / isolate knobs.
    ap.add_argument("--rate", type=float, default=0.5,
                    help="device-failure probability (dose: required; isolate: fixed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="dose: force CPU")
    ap.add_argument("--map", choices=["pf", "ohmic"], default="pf",
                    help="isolate: forward map")
    ap.add_argument("--mode", choices=["device", "fixed"], default="device",
                    help="isolate: disturbance sampler")

    args = ap.parse_args(argv)

    if args.dose:
        return _dose_main(args)
    if args.isolate:
        return _isolate_main(args)
    # Default -> gate
    return _gate_main(args)


if __name__ == "__main__":
    main()
