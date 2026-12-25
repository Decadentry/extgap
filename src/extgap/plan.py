"""Planning external test sets: precision of the gap and power to detect it."""

from __future__ import annotations

import math

from scipy import stats

from .gaps import hanley_mcneil_se

__all__ = ["gap_halfwidth", "n_ext_for_halfwidth", "power_proportion_gap", "n_ext_for_power", "auroc_gap_halfwidth"]


def _wilson_float(p: float, n: float, z: float) -> tuple[float, float]:
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def gap_halfwidth(p_int: float, n_int: int, p_ext: float, n_ext: int, level: float = 0.95) -> float:
    """Expected half-width of the Newcombe interval for the absolute gap.

    Uses the anticipated proportions directly (no rounding of counts), so the half-width
    decreases monotonically in ``n_ext`` and the size searches return the true minimum.
    """
    for p in (p_int, p_ext):
        if not 0 < p < 1:
            raise ValueError("proportions must be in (0, 1)")
    z = stats.norm.ppf(0.5 + level / 2)
    l1, u1 = _wilson_float(p_int, n_int, z)
    l2, u2 = _wilson_float(p_ext, n_ext, z)
    lo = math.sqrt((p_int - l1) ** 2 + (u2 - p_ext) ** 2)
    hi = math.sqrt((u1 - p_int) ** 2 + (p_ext - l2) ** 2)
    return (lo + hi) / 2


def n_ext_for_halfwidth(p_int: float, n_int: int, p_ext: float, halfwidth: float, level: float = 0.95, n_max: int = 1_000_000) -> int | None:
    """Smallest external n giving an expected gap-interval half-width <= ``halfwidth``.

    Returns None if even ``n_max`` is not enough (the internal test set alone is too small).
    """
    if halfwidth <= 0:
        raise ValueError("halfwidth must be > 0")
    if gap_halfwidth(p_int, n_int, p_ext, 1, level) <= halfwidth:
        return 1
    if gap_halfwidth(p_int, n_int, p_ext, n_max, level) > halfwidth:
        return None
    lo, hi = 2, n_max
    while lo < hi:
        mid = (lo + hi) // 2
        if gap_halfwidth(p_int, n_int, p_ext, mid, level) <= halfwidth:
            hi = mid
        else:
            lo = mid + 1
    return lo


def power_proportion_gap(p_int: float, n_int: int, p_ext: float, n_ext: int, alpha: float = 0.05) -> float:
    """Normal-approximation power of a two-sided two-sample test that the gap is non-zero."""
    for p in (p_int, p_ext):
        if not 0 < p < 1:
            raise ValueError("proportions must be in (0, 1)")
    pbar = (p_int * n_int + p_ext * n_ext) / (n_int + n_ext)
    se0 = math.sqrt(pbar * (1 - pbar) * (1 / n_int + 1 / n_ext))
    se1 = math.sqrt(p_int * (1 - p_int) / n_int + p_ext * (1 - p_ext) / n_ext)
    z = stats.norm.ppf(1 - alpha / 2)
    d = abs(p_int - p_ext)
    return float(stats.norm.cdf((d - z * se0) / se1) + stats.norm.cdf((-d - z * se0) / se1))


def n_ext_for_power(p_int: float, n_int: int, p_ext: float, power: float = 0.8, alpha: float = 0.05, n_max: int = 1_000_000) -> int | None:
    """Smallest external n reaching ``power`` for a fixed internal test set; None if unreachable."""
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    if p_int == p_ext:
        raise ValueError("p_int equals p_ext: there is no gap to detect")
    if power_proportion_gap(p_int, n_int, p_ext, n_max, alpha) < power:
        return None
    lo, hi = 2, n_max
    while lo < hi:
        mid = (lo + hi) // 2
        if power_proportion_gap(p_int, n_int, p_ext, mid, alpha) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def auroc_gap_halfwidth(auc_int: float, npos_int: int, nneg_int: int, auc_ext: float, npos_ext: int, nneg_ext: int, level: float = 0.95) -> float:
    """Half-width of the Wald interval for an AUROC gap from Hanley-McNeil SEs."""
    z = stats.norm.ppf(0.5 + level / 2)
    return float(z * math.hypot(hanley_mcneil_se(auc_int, npos_int, nneg_int), hanley_mcneil_se(auc_ext, npos_ext, nneg_ext)))
