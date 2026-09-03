#!/usr/bin/env python3
"""The numbers the figures and tables quote, computed from the archives.

There is no stored copy of any of these. Every one is derived here, from the arrays in ``data/``,
each time it is asked for -- so a sentence in a notebook and the figure beside it are reading the
same calculation rather than two records that can drift apart.

The results are cached for the process, because a notebook asks for them once per cell and the
whole set costs about a fifth of a second.
"""
from __future__ import annotations

import functools
import json
import math
import pathlib

import numpy as np

from mnn_torch import estimators as E

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

#: The kernel's mode decomposition depends on where its fitting grid ends, and the library default
#: is a rounded value. This is the unrounded one the reported quantities use; the rounded default
#: shifts the implemented mean by +0.003 s and the crossover by +0.017 s.
KERNEL_TMAX_TAU = 1.5 * 226.0 / 16.033

#: The comparator the substitution arms are read against, as the archive spells it.
EXP_COMPARATOR = "exp:23.4285"


def _kernel():
    """The measured relaxation, its mode expansion, and where that expansion crosses over."""
    from mnn_torch.volatile import ITO_REFERENCE, kohlrausch_modes

    tau, beta = ITO_REFERENCE["tau_kww"], ITO_REFERENCE["beta"]
    taus, w, fidelity = kohlrausch_modes(tau, beta, tmax_tau=KERNEL_TMAX_TAU)
    nz = w > 0
    implemented = float((w * taus).sum() / w.sum())
    analytic = float((tau / beta) * math.gamma(1.0 / beta))

    def crossover(tau_exp, t_max=300.0, n=2_000_000):
        """Where the mode sum first rises above a single exponential of ``tau_exp``.

        A crossover is only defined against a named comparator: the same measured kernel crosses
        an exponential of the analytic mean at 40.963 s and one of the implemented mean at
        42.907 s, so both are returned and each is labelled.
        """
        t = np.linspace(t_max / n, t_max, n)
        q = (w[:, None] * np.exp(-t[None, :] / taus[:, None])).sum(0) / w.sum()
        above = q > np.exp(-t / float(tau_exp))
        if not above.any():
            return float("nan"), float("nan")
        i = int(np.flatnonzero(above)[0])
        return float(t[i]), float(q[i])

    x_ana_s, x_ana_q = crossover(analytic)
    x_imp_s, x_imp_q = crossover(implemented)
    return {"tau": tau, "beta": beta, "n_modes_nonzero": int(nz.sum()),
            "mode_tau_min": float(taus[nz].min()), "mode_tau_max": float(taus[nz].max()),
            "implemented_mean": implemented, "analytic_mean": analytic,
            "fidelity": float(fidelity),
            "crossover_vs_analytic_mean_s": x_ana_s, "crossover_vs_analytic_mean_q": x_ana_q,
            "crossover_vs_implemented_mean_s": x_imp_s,
            "crossover_vs_implemented_mean_q": x_imp_q}


@functools.lru_cache(maxsize=1)
def values():
    """Every quoted number, keyed as the figures name it. Computed, never loaded."""
    out = {f"kernel.{k}": v for k, v in _kernel().items()}

    dv = np.load(DATA / "device.npz", allow_pickle=False)
    out["device.n_states_measured"] = int(dv["siox_sweeps"].shape[-1])
    out["device.n_states_screened"] = int(dv["siox_screened_R"].shape[0])

    st = np.load(DATA / "static.npz", allow_pickle=False)
    archs = [str(x) for x in st["archs"]]
    conds = [str(x) for x in st["conditions"]]
    for i, a in enumerate(archs):
        for c, cond in enumerate(conds):
            out[f"static.final_accuracy.{a}.{cond}"] = float(st["acc_hist"][i, c][:, -1].mean())

    # The interval rule comes from the archive. The sidecar declares a percentile bootstrap with
    # its resample count and seed; reading them here is what keeps this equal to the recorded
    # summary rather than nearly equal to it.
    hcfg = json.loads((DATA / "static.json").read_text())["homeostasis"]["config"]
    for i, d in enumerate([str(x) for x in st["homeo_datasets"]]):
        diff = st["homeo_on"][i] - st["homeo_off"][i]
        m, lo, hi = E.boot_mean_ci(list(diff), n_boot=hcfg["interval_n_boot"],
                                   seed=hcfg["interval_seed"])
        out[f"static.homeostasis.{d}.mean"] = float(m)
        out[f"static.homeostasis.{d}.ci95_low"] = float(lo)
        out[f"static.homeostasis.{d}.ci95_high"] = float(hi)
        out[f"static.homeostasis.{d}.n_positive"] = int((diff > 0).sum())

    sb = np.load(DATA / "substitution.npz", allow_pickle=False)
    for a in [str(x) for x in sb["architectures"]]:
        key = f"dmax|{a}|membrane|kww"
        if key not in sb.files:
            continue
        d = sb[key] - sb[f"dmax|{a}|membrane|{EXP_COMPARATOR}"]
        m, lo, hi = E.student_t_ci(list(d))
        stem = f"substitution.dmax_difference.{a}.membrane"
        out[f"{stem}.mean"] = float(m)
        out[f"{stem}.ci95_low"] = float(lo)
        out[f"{stem}.ci95_high"] = float(hi)
        out[f"{stem}.n_negative"] = int((d < 0).sum())

    av = np.load(DATA / "all_volatile.npz", allow_pickle=False)
    systems = [str(x) for x in av["systems"]]
    rules = [str(x) for x in av["rules"]]
    gcond = [str(x) for x in av["global_conditions"]]
    ri = rules.index("membrane")
    reported = float(json.loads((DATA / "all_volatile.json").read_text())["reported_delay_s"])
    for si, sy in enumerate(systems):
        di = int(np.nanargmin(np.abs(av["delays_s"][si] - reported)))
        intact = av["acc_global"][si, ri, gcond.index("intact"), di]
        out[f"all_volatile.{sy}.intact"] = float(np.nanmean(intact))
        for cond in ("cleared_all", "probe_only"):
            out[f"all_volatile.{sy}.{cond}"] = float(
                np.nanmean(av["acc_global"][si, ri, gcond.index(cond), di]))
        for li, ln in enumerate([str(x) for x in av["layer_names"][si]]):
            if not ln:
                continue
            delta = intact - av["acc_layer"][si, ri, li, 0, di]
            out[f"all_volatile.{sy}.delta_cleared.{ln}.mean"] = float(np.nanmean(delta))
            out[f"all_volatile.{sy}.delta_cleared.{ln}.n_positive"] = int(np.nansum(delta > 0))
    return out


def main():
    for k, v in sorted(values().items()):
        print(f"  {k:56} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
