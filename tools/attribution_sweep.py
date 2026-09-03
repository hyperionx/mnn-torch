#!/usr/bin/env python3
"""The delayed sweep and the attribution harness for an all-layer volatile network.

What this measures, and why each piece is here. The feasibility-only claim is that an all-layer
volatile network "uses distributed device state for delayed classification". Four things have to
be shown, and none of them is visible at zero hold:

  1. accuracy remains above chance after a positive input-free hold;
  2. clearing all states removes the performance;
  3. clearing layers individually shows more than one layer contributing;
  4. probe-only returns to chance.

Snapshot at end of hold, restore before every intervention. Conditions must be independent, not
cumulative: clearing conv1 and then clearing conv2 from the already-cleared state would measure
something else entirely. Every condition therefore starts from a restored copy of the same
end-of-hold state, which is also why the snapshot is taken after the hold rather than after the
write.

Necessity and sufficiency are different questions. Clearing one layer while keeping the others
tests whether that layer is necessary. Keeping one while clearing the others tests whether it is
sufficient. A layer can be neither, either, or both, and "distributed" is only earned when at
least two layers show a causal contribution -- one layer carrying everything is single-site
retention with volatile hardware attached elsewhere, and :func:`verdict` says so.

Probe-only is the floor, not a control of convenience. It skips the write entirely and holds a
zero state over the same interval, then applies the identical probe. If it does not sit at chance,
the probe is carrying the answer and nothing else in this file means anything.

The chance bound is the upper one-sided 95% clopper-pearson limit on the majority-class rate of
the test split, not 1/n_classes: a finite split is not perfectly balanced, so the naive rate would
credit a curve that had decayed to guessing the commonest class.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import netbench as NB                                    # Noqa: E402
from mnn_torch import estimators as A                     # Noqa: E402


def conditions_for(layers):
    """``intact``, ``cleared_all``, one ``cleared_<l>`` and one ``only_<l>`` per layer, ``probe_only``."""
    out = ["intact", "cleared_all"]
    out += [f"cleared_{n}" for n in layers]
    out += [f"only_{n}" for n in layers]
    out += ["probe_only"]
    return out


def _state_for(cell, cond, snap):
    """A fresh state for ``cond``, always restored from the same end-of-hold snapshot."""
    zs = cell.restore(snap)
    if cond == "intact":
        return zs
    if cond == "cleared_all":
        return cell.clear(zs)
    if cond.startswith("cleared_"):
        return cell.clear(zs, which=[cond[len("cleared_"):]])
    if cond.startswith("only_"):
        return cell.preserve_only(zs, cond[len("only_"):])
    raise ValueError(cond)


def _scorers():
    """The declared tie rules, from the one place they are defined.

    ``tie_rules.score_tie_rules`` implements the primary membrane rule, the mandatory uniform
    random-tie expectation and the recorded class-share rule, and returns per-sample scores. Only the
    all-layer attribution path lacked them, so they are imported rather than reimplemented -- a
    second copy of a scoring rule is how the two drift apart.
    """
    import tie_rules
    return tie_rules.score_tie_rules


#: Reported rules. ``membrane`` is the locked primary, ``uniform`` the mandatory sensitivity, and
#: the class-share rule -- a tie earns ``1 / n_classes`` -- is recorded and never interpreted. Its
#: key keeps the archive's spelling, ``legacy_1_over_n``.
RULE_NAMES = ("membrane", "uniform", "legacy_1_over_n")


def sweep(cell, xte, yte, delays, ncls, bs=64, shape=None):
    """``(accs, floor, cp95)`` with ``accs[cond][delay]`` a fraction correct.

    Unchanged signature and unchanged return shape: this is a thin wrapper over
    :func:`sweep_rules` scoring the locked primary alone, so every existing caller and every
    deposited record it produced are unaffected. The intervention loop exists in one place, because
    two copies of a snapshot-and-restore loop is precisely how a fix reaches only one of them.
    """
    res = sweep_rules(cell, xte, yte, delays, ncls, bs=bs, shape=shape)
    return res["accs"]["membrane"], res["floor"], res["cp95"]


def sweep_rules(cell, xte, yte, delays, ncls, bs=64, shape=None):
    """Every rule, plus per-sample decision digests, scored on the same reads.

    Returns ``{"accs": {rule: {cond: {delay: acc}}}, "floor":, "cp95":, "decision_digest":
    {cond: {delay: hex}}, "tie": {cond: {delay: {...}}}}``.

    Why the digests exist. The identities this cohort asserts -- ``cleared_all == probe_only``, and
    on a two-layer network ``only_a == cleared_b`` -- are claims about every sample, and comparing
    aggregate accuracies does not test them: two different per-sample decision sets can produce the
    identical accuracy, so an aggregate check can pass while sample-dependent state survives. Each
    digest is a blake2b over the raw bytes of the per-sample spike counts and final membranes, in
    batch order, which are exactly the variables the decision is taken from. Equality of digests is
    therefore bit-level equality of the decision variables, not of a summary of them.
    """
    score = _scorers()
    shape = shape or (lambda t, n: t[:, :n])
    floor, _ = NB.empirical_floor(yte, ncls)
    cp = NB.cp_upper(int(round(floor * len(yte))), len(yte))
    conds = conditions_for(cell.LAYERS)
    hit = {r: {c: {float(D): 0.0 for D in delays} for c in conds} for r in RULE_NAMES}
    tot = {c: {float(D): 0 for D in delays} for c in conds}
    nties = {c: {float(D): 0.0 for D in delays} for c in conds}
    mult = {c: {float(D): 0.0 for D in delays} for c in conds}
    dig = {c: {float(D): hashlib.blake2b(digest_size=16) for D in delays} for c in conds}

    n = xte.shape[1]
    with torch.no_grad():
        for s in range(0, n, bs):
            m = min(bs, n - s)
            xb = shape(xte[:, s:s + m], m)
            yb = yte[s:s + m]
            written = cell.state_after_write(xb)
            for D in delays:
                held = cell.hold_all(written, float(D))
                snap = cell.snapshot(held)              # End of hold, per the protocol
                for c in conds:
                    if c == "probe_only":
                        # The write never happens; a zero state is held over the same interval
                        zs = cell.hold_all(cell.init_states(m), float(D))
                    else:
                        zs = _state_for(cell, c, snap)
                    outs, _ = cell.reads(zs)
                    # The locked readout, not mean-then-argmax. Averaging the twelve raw read
                    # currents and taking an argmax is not the declared rule, which is integer
                    # spike counts over the probe ticks with ties resolved on the final output
                    # Membrane. The two differ by a real margin on the very cells scored here --
                    # Measured on the frozen exploratory MCSNN, 41.41% mean-argmax against
                    # 38.87% under the locked rule -- so every condition, every delay and the
                    # verdict itself would have been reported under a rule the cohort does not
                    # Claim. `spike_counts` supplies exactly what `classify` consumes, so the
                    # primary rule here and `accuracy_at_zero_hold` agree by construction.
                    cnt, mem = cell.spike_counts(outs)
                    sc = score(cnt, mem, yb, ncls)
                    for rname in RULE_NAMES:
                        hit[rname][c][float(D)] += float(sc[rname].sum())
                    mm = sc["multiplicity"]
                    nties[c][float(D)] += float((mm > 1).sum())
                    mult[c][float(D)] += float(mm.sum())
                    # Per-sample, bit-level: the variables the decision is taken from.
                    h = dig[c][float(D)]
                    h.update(cnt.detach().cpu().numpy().tobytes())
                    h.update(mem.detach().cpu().numpy().tobytes())
                    tot[c][float(D)] += m
    accs = {r: {c: {d: hit[r][c][d] / max(tot[c][d], 1) for d in tot[c]} for c in conds}
            for r in RULE_NAMES}
    tie = {c: {d: {"tie_frac": nties[c][d] / max(tot[c][d], 1),
                   "mean_multiplicity": mult[c][d] / max(tot[c][d], 1)}
               for d in tot[c]} for c in conds}
    return {"accs": accs, "floor": float(floor), "cp95": float(cp),
            "decision_digest": {c: {d: dig[c][d].hexdigest() for d in dig[c]} for c in conds},
            "tie": tie, "n_scored": {c: dict(tot[c]) for c in conds}}


def dmax_per_condition(accs, delays, floor, cp, frac=0.75):
    """Usable delay for each condition, on the declared criterion."""
    out = {}
    for c, curve in accs.items():
        ys = [curve[float(D)] for D in delays]
        v, censored = A.dmax_interp(list(map(float, delays)), ys, floor, frac, cp=cp)
        out[c] = {"dmax": float(v), "censored": bool(censored)}
    return out


def delta_necessity(accs, layers, delay):
    """``delta_l = a_intact - a_cleared_l`` at one delay, for one network.

    This, and not sufficiency, is the evidence for distributed use. Preserving a layer alone and
    beating the probe-only floor shows its state stores decodable information; it does not show
    the intact network uses it. A layer whose removal costs nothing is not used, however
    decodable its state is in isolation -- that is redundant storage. So necessity defines the
    claim and sufficiency is reported separately.
    """
    a = {c: accs[c][float(delay)] for c in accs}
    return {n: a["intact"] - a[f"cleared_{n}"] for n in layers}


def delta_sufficiency(accs, layers, delay):
    """``only_l - probe_only``: stored, decodable information. Descriptive, never the claim."""
    a = {c: accs[c][float(delay)] for c in accs}
    return {n: a[f"only_{n}"] - a["probe_only"] for n in layers}


def verdict(per_seed, layers, delay, cp, floor, min_delta=0.02):
    """Apply the locked rule across five networks, one architecture at a time.

    ``per_seed`` maps seed -> the ``accs`` dict from :func:`sweep`. The inference unit is the
    network: test samples are paired observations of one network, not independent replicates, so
    intervals are Student-t over seeds with the samples averaged inside a seed first.

    A layer shows distributed use when its seed-level ``delta_l`` is positive and resolved: mean
    above ``min_delta``, a 95% interval excluding zero, and the sign concordant across all five
    seeds. Two such layers are required, per the declared protocol. One is single-site retention
    and is named that way.
    """
    seeds = sorted(per_seed)
    out = {"delay": float(delay), "cp95": cp, "floor": floor, "seeds": seeds,
           "n_seeds": len(seeds), "per_layer": {}, "checks": {}}

    def stat(vals):
        v = np.asarray(vals, float)
        m, lo, hi = A.student_t_ci(v)
        return {"per_seed": [float(x) for x in v], "mean": float(m),
                "ci95": [float(lo), float(hi)],
                "n_positive": int((v > 0).sum()),
                "resolved": bool(lo > 0.0)}

    intact = [per_seed[s]["intact"][float(delay)] for s in seeds]
    clr_all = [per_seed[s]["cleared_all"][float(delay)] for s in seeds]
    probe = [per_seed[s]["probe_only"][float(delay)] for s in seeds]
    out["acc"] = {"intact": stat(intact), "cleared_all": stat(clr_all),
                  "probe_only": stat(probe)}

    # The operational checks, required of every seed rather than of the mean
    out["checks"]["above_chance_every_seed"] = bool(all(a > cp for a in intact))
    out["checks"]["cleared_all_at_chance_every_seed"] = bool(all(a <= cp for a in clr_all))
    out["checks"]["probe_only_at_chance_every_seed"] = bool(all(a <= cp for a in probe))

    contributing = []
    for n in layers:
        dn = stat([delta_necessity(per_seed[s], layers, delay)[n] for s in seeds])
        ds = stat([delta_sufficiency(per_seed[s], layers, delay)[n] for s in seeds])
        used = bool(dn["resolved"] and dn["mean"] > min_delta
                    and dn["n_positive"] == len(seeds))
        out["per_layer"][n] = {"delta_necessity": dn, "delta_sufficiency": ds,
                              "distributed_use": used}
        if used:
            contributing.append(n)
    out["contributing"] = contributing
    out["checks"]["two_or_more_layers_used"] = len(contributing) >= 2
    out["distributed"] = bool(all(out["checks"].values()))
    out["reading"] = ("distributed use of retained state" if out["distributed"] else
                      "single-site retention" if len(contributing) == 1
                      and out["checks"]["above_chance_every_seed"] else
                      "not established")
    return out


def assert_cleared_all_matches_probe_only(accs, delays, tol=0.0):
    """``cleared_all`` and ``probe_only`` must coincide, or hidden state survived the clear.

    Both are a zero state read through the identical probe, so any difference means something
    sample-dependent outlived the intervention -- a neuronal membrane, a cached activation, or a
    layer the clear did not reach. Checked at every delay, not just the reported one.
    """
    bad = []
    for D in delays:
        a, b = accs["cleared_all"][float(D)], accs["probe_only"][float(D)]
        if abs(a - b) > tol:
            bad.append((float(D), a, b))
    return bad


def main(argv=None):
    print(__doc__.splitlines()[0])
    print("  conditions:", ", ".join(conditions_for(("conv1", "conv2", "fc1"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
