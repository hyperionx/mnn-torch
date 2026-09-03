#!/usr/bin/env python3
"""The declared tie rules and the read that feeds them, in the one place they are defined.

Why this file exists. These three rules are what the deposited curves are scored under -- the
archive's ``arm_rules`` axis is exactly ``membrane``, ``uniform`` and ``legacy_1_over_n`` -- and
every driver that scores a run imports them from here. A scoring rule with two copies is a
scoring rule that drifts, and the deposited numbers were produced by these exact lines.

``spike_head_and_membrane`` is here for the same reason: the membrane tie rule needs the output
layer's final membrane, which the cell's own spike head computes and discards, so this mirrors it
and returns both. Its own note records that the duplication is a risk and that a test pins the
spike counts bit-identical to the head it mirrors.
"""
from __future__ import annotations

import torch

from mnn_torch.networks import delayed_readout

#: Reported rules. ``membrane`` is the locked primary, ``uniform`` the mandatory sensitivity, and
#: the class-share rule -- a tie earns one class's share, ``1 / n_classes`` -- is recorded and never
#: interpreted. Its key keeps the archive's spelling, ``legacy_1_over_n``, because the deposited
#: records are indexed by that string; the prose calls it the class-share rule and means this key.
RULE_NAMES = ("membrane", "uniform", "legacy_1_over_n")


def spike_head_and_membrane(cell, outs, gen=None):
    """Mirror of ``SpikingCell.spike_head`` that also returns the final output membrane.

    It is a mirror rather than a wrapper because the membrane is a local of that method and is
    discarded. The duplication is a risk -- a drift between the two would silently produce a
    different classifier -- so the test asserts the spike counts are bit-identical to
    ``spike_head``'s for the same generator, which also pins the noise draw order.

    The membrane returned is the one belonging to the output layer in both architectures: ``lif3``
    on the conv path, ``lif2`` on the dense path. On the dense path ``lif1`` is the hidden layer and
    is deliberately not used.
    """
    net = cell.net
    A, C = cell.A, cell.C
    # Mirror ``OutputVolatileCell.spike_head``, not netbench's. On the dense path netbench routes the
    # read through ``lif1 -> fc2 -> lif2`` because ``fc1`` was the volatile layer there; here ``fc2``
    # IS the read layer, so applying it again would double-count it and the read goes straight into
    # ``lif2``. Mirroring the wrong one raised a shape error on MSNN, which is the visible form of a
    # divergence that would otherwise have produced a different classifier on that architecture.
    out_lif = net.lif3 if cell.kind == "conv" else net.lif2
    mem = out_lif.init_leaky()
    rec = []
    for r, out in enumerate(outs):
        cur = out if cell.scale is None else (out - cell.mu[r]) / cell.scale
        if gen is not None and cell.args.noise > 0:
            cur = cur + cell.args.noise * torch.randn(cur.shape, generator=gen)
        cur = A * cur + C
        sp, mem = out_lif(cur, mem)
        rec.append(sp)
    return delayed_readout(torch.stack(rec), cell.R), mem


def resolve_ties(counts, mem):
    """The declared deterministic readout.

    Maximise spike count; then, only among the classes tied at that maximum, take the largest final
    output-membrane potential. The membrane never overrides a clean winner -- it is consulted solely
    to separate classes that finished level, so a class losing on count can never win on membrane.

    Its advantage is reproducibility, not accuracy. Measured on seed 30's 243 tied validation
    samples: the membrane rule is correct on 34.57 % against 35.14 % expected from resolving the same
    ties uniformly at random -- i.e. -0.57 pp, and worse on the 2-way (37.50 vs 38.86 %) and 3-way
    (20.83 vs 23.61 %) ties that are 95 % of all ties. **No claim is made that the membrane potential
    recovers sub-threshold information.** It is used because it is deterministic and label-free, so the
    decision is reproducible rather than sampled.

    Integer spike counts over R = 12 ticks give only 13 possible scores for 10 classes, and the state
    fades during the window, so level finishes are frequent and grow as every count crowds toward zero.
    """
    mx = counts.max(1, keepdim=True).values
    tied = counts == mx
    masked = torch.where(tied, mem, torch.full_like(mem, float("-inf")))
    return masked.argmax(1), tied.sum(1)


def score_tie_rules(counts, mem, y, ncls):
    """Both declared tie rules on the same counts. Returns per-sample scores.

    ``membrane`` -- primary. Deterministic and label-free: maximise count, then take the largest final
    output membrane among the tied classes only.

    ``uniform`` -- mandatory sensitivity. The principled random-tie expectation

        s_i = 1[y_i in T_i] / |T_i|

    Where ``T_i`` is the tied set. This is what resolving the tie uniformly at random earns in
    expectation, and it is the correct reference against which the membrane rule shows no advantage.

    Neither is the class-share rule, which is recorded and not interpreted, because it is biased in
    both directions rather than merely conservative: it under-credits a tie that contains the true
    class (0.1 against 1/m) and awards 0.1 to a tie that does not contain it, where the correct
    score is 0. It is computed all the same, because the deposited records carry it.

    The two rules agree exactly on untied samples, so any difference between them is carried entirely
    by the tied fraction.
    """
    mx = counts.max(1, keepdim=True).values
    tied = counts == mx
    m = tied.sum(1)
    masked = torch.where(tied, mem, torch.full_like(mem, float("-inf")))
    s_memb = (masked.argmax(1) == y).float()
    in_set = tied.gather(1, y.view(-1, 1)).squeeze(1).float()
    s_unif = in_set / m.float()
    s_old = ((counts.argmax(1) == y) & (m == 1)).float() + (m > 1).float() / ncls
    return {"membrane": s_memb, "uniform": s_unif, "legacy_1_over_n": s_old,
            "multiplicity": m, "true_in_tied_set": in_set}
