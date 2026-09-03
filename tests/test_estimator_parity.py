"""The two copies of the usable-delay estimator must agree, case for case.

``mnn_torch.estimators`` carries a copy of ``iso_dec`` / ``dmax_interp`` that also
lives inside the delay instrument, ``tools/netbench.py``. That duplication is
deliberate: it is what lets a published interval be re-derived without executing
the instrument that produced it. If the estimators module imported the instrument's
implementation, the re-derivation would be circular.

The redundancy is only worth anything if the two are actually identical, which is
a claim, not a given. This file is the evidence for it.

Randomised rather than hand-picked, because the interesting cases are the ones a
person would not think to write: exact ties on the threshold, a curve that never
crosses, a curve that starts below the chance gate, plateaux that the
pool-adjacent-violators pass has to merge.
"""
from __future__ import annotations

import numpy as np
import pytest

import netbench as NB
from mnn_torch import estimators as A

#: Randomised cases per estimator. The module docstring in estimators.py quotes 600.
N_CASES = 600

#: One fixed generator, so a failure is reproducible rather than anecdotal.
RNG_SEED = 20260808


def _cases(n=N_CASES):
    """Curves spanning the shapes the estimator has to survive."""
    rng = np.random.default_rng(RNG_SEED)
    out = []
    for i in range(n):
        k = int(rng.integers(2, 20))
        delays = np.sort(rng.choice(np.arange(0, 240), size=k, replace=False))
        delays = delays.astype(float)
        delays[0] = 0.0
        kind = i % 6
        if kind == 0:                        # Clean monotone decay
            y = np.linspace(0.9, 0.1, k)
        elif kind == 1:                      # Noisy, needs real pooling
            y = np.clip(np.linspace(0.9, 0.1, k) + rng.normal(0, 0.15, k), 0, 1)
        elif kind == 2:                      # Never crosses -> censored
            y = np.full(k, 0.9) - rng.random(k) * 0.01
        elif kind == 3:                      # Starts at/below the chance gate
            y = np.full(k, 0.1) + rng.normal(0, 0.01, k)
        elif kind == 4:                      # Long plateaux and exact ties
            y = np.repeat(np.linspace(0.9, 0.2, max(2, k // 3)),
                          3)[:k].astype(float)
            if y.size < k:
                y = np.pad(y, (0, k - y.size), constant_values=y[-1])
        else:                                # Non-monotone, ascending runs
            y = np.clip(rng.random(k), 0, 1)
        out.append((delays, [float(v) for v in y]))
    return out


def test_the_instrument_really_carries_its_own_copy():
    """If the instrument ever imports the estimators copy, the parity is circular."""
    assert hasattr(NB, "iso_dec") and hasattr(NB, "dmax_interp")
    assert NB.iso_dec is not A.iso_dec, (
        "the instrument is reusing the estimators implementation; the second call "
        "path no longer exists and re-derivation proves nothing")
    assert NB.dmax_interp is not A.dmax_interp


def test_iso_dec_agrees_on_every_case():
    mismatches = []
    for i, (_d, y) in enumerate(_cases()):
        a = np.asarray(A.iso_dec(y), dtype=float)
        b = np.asarray(NB.iso_dec(y), dtype=float)
        if a.shape != b.shape or not np.array_equal(a, b):
            mismatches.append(i)
    assert not mismatches, (
        f"{len(mismatches)}/{N_CASES} isotonic fits differ, first at case "
        f"{mismatches[:5]}")


@pytest.mark.parametrize("frac", [0.5, 0.75, 0.9, 0.95])
def test_dmax_interp_agrees_on_every_case(frac):
    """Bit equality, not tolerance: these are the same algorithm or they are not."""
    mismatches = []
    for i, (delays, y) in enumerate(_cases()):
        floor, cp = 0.1, 0.10725249613952191
        got_a = A.dmax_interp(delays, y, floor, frac, cp=cp)
        got_b = NB.dmax_interp(delays, y, floor, frac, cp=cp)
        if got_a != got_b:
            mismatches.append((i, got_a, got_b))
    assert not mismatches, (
        f"{len(mismatches)}/{N_CASES} usable delays differ at frac={frac}; "
        f"first: {mismatches[:3]}")


def test_dmax_interp_agrees_with_the_gate_disabled():
    """``cp=None`` is a distinct branch and has to match too."""
    bad = [i for i, (d, y) in enumerate(_cases(200))
           if A.dmax_interp(d, y, 0.1, 0.75) != NB.dmax_interp(d, y, 0.1, 0.75)]
    assert not bad, f"{len(bad)} cases differ with no chance gate: {bad[:5]}"


def test_censoring_flag_is_part_of_the_comparison():
    """A censored result and a grid-edge result are different claims.

    Both copies return ``(value, censored)``. Comparing only the value would let
    one copy silently report a measured 226 s where the other reports "never
    crossed the criterion inside the grid".
    """
    delays = np.array([0.0, 10.0, 50.0, 226.0])
    flat = [0.9, 0.9, 0.9, 0.9]
    a = A.dmax_interp(delays, flat, 0.1, 0.75, cp=0.107)
    b = NB.dmax_interp(delays, flat, 0.1, 0.75, cp=0.107)
    assert a == b == (226.0, True), (a, b)


def test_chance_gate_returns_zero_not_censored():
    delays = np.array([0.0, 10.0, 50.0])
    at_chance = [0.10, 0.10, 0.10]
    a = A.dmax_interp(delays, at_chance, 0.1, 0.75, cp=0.10725249613952191)
    b = NB.dmax_interp(delays, at_chance, 0.1, 0.75, cp=0.10725249613952191)
    assert a == b == (0.0, False), (a, b)
