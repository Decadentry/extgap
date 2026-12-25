"""Internal-to-external performance gaps with confidence intervals.

A "gap" here is always internal minus external (positive = worse externally).
Three scales are reported because papers mix them:

* absolute gap in metric units (e.g. 0.05 = 5 percentage points),
* relative drop, 1 - external / internal (e.g. 0.055 = 5.5 % of the internal value),
* logit gap, logit(internal) - logit(external), which is roughly constant across
  baseline levels and is the scale used for pooling in :mod:`extgap.meta`.

All functions treat the internal and external test sets as independent samples.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

__all__ = [
    "Gap",
    "wilson_interval",
    "proportion_gap",
    "hanley_mcneil_se",
    "auroc_gap",
    "mean_gap",
    "bootstrap_gap",
    "relative_to_absolute",
    "absolute_to_relative",
]


@dataclass
class Gap:
    """Result of a gap estimate. Intervals are (lower, upper)."""

    metric: str
    internal: float
    external: float
    abs_gap: float
    abs_ci: tuple[float, float]
    rel_drop: float
    rel_ci: tuple[float, float]
    logit_gap: float | None
    logit_se: float | None
    logit_ci: tuple[float, float] | None
    level: float
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


def _z(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    return float(stats.norm.ppf(0.5 + level / 2))


def _check_counts(k: int, n: int, name: str) -> None:
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"{name}: need 0 <= k <= n and n > 0 (got k={k}, n={n})")


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    _check_counts(k, n, "wilson_interval")
    z = _z(level)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def proportion_gap(k_int: int, n_int: int, k_ext: int, n_ext: int, level: float = 0.95, metric: str = "proportion") -> Gap:
    """Gap for a proportion-type metric (accuracy, sensitivity, specificity, PPV...).

    Absolute gap: Newcombe hybrid score interval (method 10).
    Relative drop: log risk-ratio (Katz) interval, transformed.
    Logit gap: Wald on the log odds ratio with a 0.5 continuity correction when a cell is 0.
    """
    _check_counts(k_int, n_int, "internal")
    _check_counts(k_ext, n_ext, "external")
    p1, p2 = k_int / n_int, k_ext / n_ext
    l1, u1 = wilson_interval(k_int, n_int, level)
    l2, u2 = wilson_interval(k_ext, n_ext, level)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    z = _z(level)
    # relative drop via log ratio of external to internal
    a, b = k_ext, k_int
    if a in (0, n_ext) or b in (0, n_int):
        # 0.5 continuity correction to successes and failures keeps both arms' variance positive
        a, b, ne, ni = a + 0.5, b + 0.5, n_ext + 1.0, n_int + 1.0
    else:
        ne, ni = n_ext, n_int
    lr = math.log((a / ne) / (b / ni))
    se_lr = math.sqrt(1 / a - 1 / ne + 1 / b - 1 / ni)
    rel = 1 - p2 / p1 if p1 > 0 else float("nan")
    rel_ci = (1 - math.exp(lr + z * se_lr), 1 - math.exp(lr - z * se_lr)) if p1 > 0 else (float("nan"), float("nan"))
    # logit gap
    cells = [k_int, n_int - k_int, k_ext, n_ext - k_ext]
    cc = 0.5 if min(cells) == 0 else 0.0
    a1, b1, a2, b2 = (c + cc for c in cells)
    lg = math.log(a1 / b1) - math.log(a2 / b2)
    se = math.sqrt(1 / a1 + 1 / b1 + 1 / a2 + 1 / b2)
    return Gap(metric, p1, p2, d, (lo, hi), rel, rel_ci, lg, se, (lg - z * se, lg + z * se), level, "newcombe+katz+wald-logit")


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) standard error of an AUROC."""
    if not 0 < auc < 1:
        raise ValueError("auc must be in (0, 1)")
    if n_pos < 1 or n_neg < 1:
        raise ValueError("need at least one positive and one negative case")
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


def auroc_gap(auc_int: float, npos_int: int, nneg_int: int, auc_ext: float, npos_ext: int, nneg_ext: int, level: float = 0.95) -> Gap:
    """Gap for two AUROCs from independent test sets (Hanley-McNeil SEs).

    The logit-scale interval is usually better behaved near 1 than the absolute one.
    """
    z = _z(level)
    s1 = hanley_mcneil_se(auc_int, npos_int, nneg_int)
    s2 = hanley_mcneil_se(auc_ext, npos_ext, nneg_ext)
    d = auc_int - auc_ext
    sd = math.hypot(s1, s2)
    lg = _logit(auc_int) - _logit(auc_ext)
    sl = math.hypot(s1 / (auc_int * (1 - auc_int)), s2 / (auc_ext * (1 - auc_ext)))
    # relative drop via delta method on log ratio
    lr = math.log(auc_ext / auc_int)
    slr = math.hypot(s1 / auc_int, s2 / auc_ext)
    rel_ci = (1 - math.exp(lr + z * slr), 1 - math.exp(lr - z * slr))
    return Gap("auroc", auc_int, auc_ext, d, (d - z * sd, d + z * sd), 1 - auc_ext / auc_int, rel_ci, lg, sl, (lg - z * sl, lg + z * sl), level, "hanley-mcneil")


def mean_gap(m_int: float, sd_int: float, n_int: int, m_ext: float, sd_ext: float, n_ext: int, level: float = 0.95, metric: str = "mean") -> Gap:
    """Gap for a per-case mean metric (e.g. mean Dice) with a Welch t interval.

    For metrics bounded in (0, 1) a logit gap of the means is also reported (delta method),
    which is an approximation; use :func:`bootstrap_gap` when per-case values are available.
    """
    if n_int < 2 or n_ext < 2:
        raise ValueError("need n >= 2 in each test set")
    if sd_int < 0 or sd_ext < 0:
        raise ValueError("standard deviations must be >= 0")
    if m_int <= 0 or m_ext <= 0:
        raise ValueError("mean_gap needs positive means (relative drop is undefined otherwise)")
    v1, v2 = sd_int**2 / n_int, sd_ext**2 / n_ext
    se = math.sqrt(v1 + v2)
    d = m_int - m_ext
    if se > 0:
        df = (v1 + v2) ** 2 / ((v1**2 / (n_int - 1)) + (v2**2 / (n_ext - 1)))
        t = float(stats.t.ppf(0.5 + level / 2, df))
    else:
        t = 0.0
    z = _z(level)
    lr_se = math.hypot(math.sqrt(v1) / m_int, math.sqrt(v2) / m_ext)
    lr = math.log(m_ext / m_int)
    rel_ci = (1 - math.exp(lr + z * lr_se), 1 - math.exp(lr - z * lr_se))
    lg = sl = lci = None
    if 0 < m_int < 1 and 0 < m_ext < 1:
        lg = _logit(m_int) - _logit(m_ext)
        sl = math.hypot(math.sqrt(v1) / (m_int * (1 - m_int)), math.sqrt(v2) / (m_ext * (1 - m_ext)))
        lci = (lg - z * sl, lg + z * sl)
    return Gap(metric, m_int, m_ext, d, (d - t * se, d + t * se), 1 - m_ext / m_int, rel_ci, lg, sl, lci, level, "welch")


def bootstrap_gap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_int: Sequence,
    s_int: Sequence,
    y_ext: Sequence,
    s_ext: Sequence,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
    groups_int: Sequence | None = None,
    groups_ext: Sequence | None = None,
    name: str = "metric",
) -> Gap:
    """Percentile bootstrap of the gap from per-case labels and scores.

    Only the point logit gap is filled (no logit SE/CI) because the bootstrap is done on the metric scale.
    ``metric(y, s)`` is any function (e.g. ``sklearn.metrics.roc_auc_score``). If
    ``groups_*`` are given (patient ids), whole patients are resampled. Replicates where
    the metric fails (e.g. one class only) are skipped and counted in ``method``.
    """
    _z(level)
    rng = np.random.default_rng(seed)
    yi, si, ye, se_ = (np.asarray(a) for a in (y_int, s_int, y_ext, s_ext))
    if len(yi) != len(si) or len(ye) != len(se_):
        raise ValueError("labels and scores must have equal length")
    if len(yi) == 0 or len(ye) == 0:
        raise ValueError("empty test set")

    def _index_sampler(n, groups):
        if groups is None:
            return lambda: rng.integers(0, n, n)
        g = np.asarray(groups)
        if len(g) != n:
            raise ValueError("groups must match the number of cases")
        uniq = np.unique(g)
        members = [np.flatnonzero(g == u) for u in uniq]
        return lambda: np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])

    draw_i = _index_sampler(len(yi), groups_int)
    draw_e = _index_sampler(len(ye), groups_ext)
    mi, me = float(metric(yi, si)), float(metric(ye, se_))
    if not (np.isfinite(mi) and np.isfinite(me)):
        raise ValueError("metric is not finite on the full internal or external sample (e.g. only one class present)")
    diffs, rels, failed = [], [], 0
    for _ in range(n_boot):
        a, b = draw_i(), draw_e()
        try:
            vi, ve = float(metric(yi[a], si[a])), float(metric(ye[b], se_[b]))
        except ValueError:
            failed += 1
            continue
        if not (np.isfinite(vi) and np.isfinite(ve)):
            failed += 1
            continue
        diffs.append(vi - ve)
        rels.append(1 - ve / vi if vi != 0 else np.nan)
    if len(diffs) < max(10, n_boot // 2):
        raise ValueError("too many failed bootstrap replicates")
    alpha = (1 - level) / 2
    d = np.asarray(diffs)
    r = np.asarray(rels)
    r = r[np.isfinite(r)]
    rel_ci = (float(np.quantile(r, alpha)), float(np.quantile(r, 1 - alpha))) if r.size else (float("nan"), float("nan"))
    lg = sl = lci = None
    if 0 < mi < 1 and 0 < me < 1:
        lg = _logit(mi) - _logit(me)
    return Gap(
        name, mi, me, mi - me,
        (float(np.quantile(d, alpha)), float(np.quantile(d, 1 - alpha))),
        1 - me / mi if mi != 0 else float("nan"),
        rel_ci,
        lg, sl, lci, level, f"percentile bootstrap B={n_boot} failed={failed}",
    )


def relative_to_absolute(rel_drop: float, internal: float) -> float:
    """Convert a relative drop (fraction of the internal value) to an absolute gap."""
    return rel_drop * internal


def absolute_to_relative(abs_gap: float, internal: float) -> float:
    """Convert an absolute gap to a relative drop."""
    if internal == 0:
        raise ValueError("internal value is 0")
    return abs_gap / internal
