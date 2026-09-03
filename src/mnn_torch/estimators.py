"""Registered estimators: usable delay, chance gate, and interval construction.

Why there are two copies of ``dmax_interp``, and why that must stay. The delay instrument
(``tools/netbench.py``) carries its own ``iso_dec``/``dmax_interp``. The versions here are a
verbatim copy reached by an independent call path, and that redundancy is the point: it is what
lets a reported interval be re-derived without executing the instrument that produced it.
``tests/test_estimator_parity.py`` is the evidence that the two agree.

Registered estimators: usable delay, chance gate, and interval construction.

Why there are two copies of ``dmax_interp``, and why that must stay
------------------------------------------------------------------
The delay instrument (:mod:`tools/netbench.py`) carries its own
``iso_dec``/``dmax_interp``. The versions here are a verbatim copy, reached by an
independent call path, and that redundancy is the point: it is what lets the
published intervals be re-derived without executing the instrument that produced
them. If this module imported the instrument's implementation instead, the
re-derivation would be circular and would verify nothing.

The two are checked against each other, not assumed equal: see
``tests/test_estimator_parity.py``, which agrees on 600 randomised cases.
**Do not "deduplicate" these.**

Interval conventions
--------------------
* Usable delay is read from an isotonic non-increasing fit at
  ``floor + frac * (ceiling - floor)``, where ``ceiling`` is the isotonic-pooled
  value at zero delay -- never the raw peak, which is higher.
* The chance gate is the upper one-sided 95% Clopper-Pearson bound on the
  majority-class rate, not ``1 / n_classes``.
* Delay intervals are seed-clustered: ``N_BOOT`` resamples of seeds (not of
  replicates, which would be pseudoreplication) from one shared paired matrix
  under ``default_rng(BOOT_SEED)``.
* Complete-SNN factors use Student-*t* intervals over their five seeds, because
  five is too few for a percentile bootstrap to mean anything.
* The paired regulariser difference over twenty seeds uses a percentile
  bootstrap, which is what its archive declares. See :func:`boot_mean_ci` and
  :data:`PAIRED_N_BOOT` for why that resample count is not :data:`N_BOOT`.
"""
from __future__ import annotations


# ============================================================================
# Usable delay, chance gate, intervals
# ============================================================================

import numpy as np

__all__ = [
    "N_BOOT", "BOOT_SEED", "PAIRED_N_BOOT", "make_rng", "paired_resample_matrix",
    "iso_dec", "dmax_interp", "cp_upper", "boot_ci", "boot_mean_ci", "student_t_ci",
]

#: Resamples for every seed-clustered delay interval reported.
N_BOOT = 4000

#: The one seed every bootstrap draws from. Pinned so a re-derivation reproduces
#: the published interval exactly rather than approximately.
BOOT_SEED = 0

#: Resamples for the paired twenty-seed difference, which is not ``N_BOOT``.
#:
#: recovered, not chosen. The archive declares a percentile bootstrap and carries
#: the intervals, but the producer that made them is not in this tree. At
#: ``N_BOOT`` this module reproduced them only to about two decimal places, which
#: would have replaced a deposited number with a nearly-equal one. A grid over
#: eight resample counts and seven seeds has exactly one combination that
#: reproduces both datasets to every deposited digit -- 10000 draws at
#: ``BOOT_SEED`` -- so that is the setting, and it is declared here and in the
#: archive's own configuration rather than remembered.
PAIRED_N_BOOT = 10000


def make_rng(seed: int = BOOT_SEED) -> np.random.Generator:
    """The bootstrap generator. ``default_rng``, never the legacy global state."""
    return np.random.default_rng(seed)


def paired_resample_matrix(n_seeds: int, n_boot: int = N_BOOT,
                           seed: int = BOOT_SEED) -> np.ndarray:
    """``(n_boot, n_seeds)`` seed indices, drawn once and shared across arms.

    Sharing the matrix is what makes the comparison paired: every arm sees the
    same resampled seeds in the same order, so the interval is on the difference
    rather than on two independent estimates.
    """
    return make_rng(seed).integers(0, n_seeds, size=(n_boot, n_seeds))


def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Upper one-sided ``1 - alpha`` Clopper-Pearson bound on ``k / n``."""
    from scipy.stats import beta as _beta
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(_beta.ppf(1.0 - alpha, k + 1, n - k))


def iso_dec(y):
    """Pool-adjacent-violators non-increasing fit (equal weights).

    Byte-identical to the instrument's implementation. The redundancy this module
    provides is an independent call path, not an independent algorithm -- so this
    function must stay a copy, and must not be "improved".
    """
    blocks = [[float(v), 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0] - 1e-15:
            s = blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]
            n = blocks[i][1] + blocks[i + 1][1]
            blocks[i:i + 2] = [[s / n, n]]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, n in blocks:
        out += [v] * n
    return np.asarray(out)


def dmax_interp(delays, accs, floor, frac, cp=None):
    """``(D_max, censored)`` at ``floor + frac * (ceiling - floor)``.

    ``ceiling`` is the isotonic value at ``delays[0]``. Returns ``0.0`` when the
    zero-delay accuracy fails the chance gate ``cp``, and ``(delays[-1], True)``
    when the criterion is never crossed inside the grid -- censored, not
    extrapolated.

    Verbatim copy of the instrument's estimator, with NO first-failure break --
    see the module docstring.
    """
    d = np.asarray(delays, float)
    a = iso_dec(accs)
    if cp is not None and a[0] <= cp:
        return 0.0, False
    th = floor + frac * (a[0] - floor)
    if a[0] < th or not np.isfinite(th):
        return 0.0, False
    below = np.where(a < th)[0]
    if below.size == 0:
        return float(d[-1]), True                      # Censored at the grid edge
    i = int(below[0])
    if i == 0:
        return 0.0, False
    a0, a1 = a[i - 1], a[i]
    f = 0.0 if a0 == a1 else (a0 - th) / (a0 - a1)
    return float(d[i - 1] + f * (d[i] - d[i - 1])), False


def boot_ci(vals, n_boot: int = N_BOOT, seed: int = BOOT_SEED, pct=(2.5, 97.5)):
    """Percentile bootstrap interval over ``vals``. Returns ``(lo, hi)``."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return (float("nan"), float("nan"))
    rng = make_rng(seed)
    draws = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return (float(np.percentile(draws, pct[0])), float(np.percentile(draws, pct[1])))


def boot_mean_ci(vals, n_boot: int = PAIRED_N_BOOT, seed: int = BOOT_SEED):
    """``(mean, lo, hi)`` with a percentile-bootstrap interval on the mean.

    The same shape as :func:`student_t_ci`, so a call site can be moved from one
    to the other without rearranging what it unpacks. Use this where the archive
    declares a percentile bootstrap; use :func:`student_t_ci` where it declares
    Student-*t* over five seeds.
    """
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    lo, hi = boot_ci(v, n_boot=n_boot, seed=seed)
    return (float(v.mean()) if v.size else float("nan"), lo, hi)


#: Two-sided 95% Student-t multipliers, by sample size. Spelled out rather than
#: computed so a missing scipy cannot silently change a published interval.
_T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
        8: 2.365, 9: 2.306, 10: 2.262, 20: 2.093}


def student_t_ci(vals):
    """``(mean, lo, hi)`` on the mean of ``vals`` at 95%, Student-*t*.

    Used for the complete-SNN factors, where five seeds is too few for a
    percentile bootstrap to be meaningful.
    """
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n < 2:
        return (float(v.mean()) if n else float("nan"), float("nan"), float("nan"))
    t = _T95.get(n)
    if t is None:
        from scipy.stats import t as _tdist
        t = float(_tdist.ppf(0.975, n - 1))
    h = t * v.std(ddof=1) / np.sqrt(n)
    m = float(v.mean())
    return (m, m - h, m + h)


# ============================================================================
# Small shared helpers
# ============================================================================
import numpy as np
from scipy.stats import linregress


def sort_multiple_arrays(key_array: np.ndarray, *arrays_to_sort: np.ndarray):
    """
    Sorts multiple arrays based on the values in `key_array`.

    Args:
    - key_array: The array used as a sorting key.
    - arrays_to_sort: The arrays that will be sorted in the same way as `key_array`.

    Returns:
    - The sorted key_array, followed by all the other sorted arrays.
    """
    # Get the indices that would sort the key array
    sorted_indices = np.argsort(key_array)

    # Sort all arrays using the sorted indices
    sorted_key_array = key_array[sorted_indices]
    sorted_arrays = [array[sorted_indices] for array in arrays_to_sort]

    return sorted_key_array, *sorted_arrays


def compute_multivariate_linear_regression(x: np.ndarray, *y_arrays: np.ndarray):
    """
    Computes the multivariate linear regression parameters (slopes, intercepts, residuals).

    Args:
    - x: The independent variable.
    - y_arrays: Multiple dependent variables.

    Returns:
    - slopes: The slope of the regression for each dependent variable.
    - intercepts: The intercept of the regression for each dependent variable.
    - covariance_matrix: The covariance matrix of the residuals across all dependent variables.
    """
    slopes = []
    intercepts = []
    residuals_list = []

    for y in y_arrays:
        # Perform linear regression on x and y
        regression_result = linregress(x, y)

        # Store regression parameters
        slopes.append(regression_result.slope)
        intercepts.append(regression_result.intercept)

        # Compute residuals (actual - predicted values)
        predicted_y = regression_result.slope * x + regression_result.intercept
        residuals = y - predicted_y
        residuals_list.append(residuals)

    # Convert lists to numpy arrays
    slopes_array = np.array(slopes, dtype=np.float32)
    intercepts_array = np.array(intercepts, dtype=np.float32)
    residuals_array = np.array(residuals_list, dtype=np.float32)

    # Compute the covariance matrix of the residuals
    covariance_matrix = np.cov(residuals_array)

    return slopes_array, intercepts_array, covariance_matrix


def predict_with_multivariate_linear_regression(
    x: np.ndarray,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    covariance_matrix: np.ndarray,
):
    """
    Predicts values using a multivariate linear regression model, including deviations based on residuals.

    Args:
    - x: The input values to predict for.
    - slopes: The slopes for the linear regression model.
    - intercepts: The intercepts for the linear regression model.
    - covariance_matrix: The covariance matrix of the residuals.

    Returns:
    - deviated_fit: The predicted values with added deviations from the covariance matrix.
    """
    # Calculate the linear fit (dot product between x and slopes, plus intercepts)
    linear_fit = np.einsum("i...,j->i...j", x, slopes) + np.einsum(
        "i...,j->i...j", np.ones(x.shape), intercepts
    )

    # Generate deviations based on the covariance matrix
    linear_deviations = np.random.multivariate_normal(
        mean=np.zeros(2), cov=covariance_matrix, size=x.shape[0]
    )

    # Add deviations to the linear fit to get the final predicted values
    deviated_fit = linear_fit + linear_deviations

    # Summarize and return the result
    return np.sum(deviated_fit, axis=-1)


# --------------------------------------------------------------------------
# Small shared helpers
# --------------------------------------------------------------------------

def log(msg: str) -> None:
    """Unbuffered progress line, so a pooled worker's output is not lost."""
    print(msg, flush=True)


def utcnow() -> str:
    """UTC timestamp for a record, second resolution, ``Z``-suffixed."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
