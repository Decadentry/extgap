"""Random-effects pooling of internal-external gaps across studies.

Input: one effect ``y`` per study (e.g. a logit gap from :func:`extgap.gaps.proportion_gap`)
and its sampling variance ``v``. Implements DerSimonian-Laird and REML estimates of the
between-study variance, the Hartung-Knapp-Sidik-Jonkman (HKSJ) interval, a prediction
interval, a one-covariate meta-regression and a two-group subgroup test.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import optimize, stats

__all__ = ["MetaResult", "random_effects", "meta_regression", "subgroup_test"]


@dataclass
class MetaResult:
    k: int
    mu: float
    se: float
    ci: tuple[float, float]
    tau2: float
    i2: float
    q: float
    q_p: float
    pi: tuple[float, float] | None
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


def _arrays(y: Sequence[float], v: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    v = np.asarray(v, dtype=float)
    if y.shape != v.shape or y.ndim != 1:
        raise ValueError("y and v must be 1-D and of equal length")
    if len(y) < 2:
        raise ValueError("need at least two studies")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(v))):
        raise ValueError("y and v must be finite")
    if np.any(v <= 0):
        raise ValueError("variances must be > 0")
    return y, v


def _tau2_dl(y: np.ndarray, v: np.ndarray) -> float:
    w = 1 / v
    mu = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - mu) ** 2)
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    return float(max(0.0, (q - (len(y) - 1)) / c))


def _tau2_reml(y: np.ndarray, v: np.ndarray) -> float:
    def negll(t2: float) -> float:
        w = 1 / (v + t2)
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + t2)) + math.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))

    upper = max(10 * float(np.var(y, ddof=1)), 1e-8) + float(np.max(v))
    res = optimize.minimize_scalar(negll, bounds=(0.0, upper), method="bounded", options={"xatol": 1e-10})
    t2 = float(res.x)
    return 0.0 if negll(0.0) <= negll(t2) else t2


def random_effects(y: Sequence[float], v: Sequence[float], method: str = "REML", hksj: bool = True, level: float = 0.95) -> MetaResult:
    """Random-effects pooled effect.

    ``method``: "REML" or "DL". ``hksj``: use the HKSJ variance with a t(k-1) quantile
    (recommended with few studies); otherwise a normal Wald interval. The HKSJ variance is the
    truncated variant (never smaller than the Wald variance). The prediction interval uses
    t(k-2), sqrt(tau^2 + SE^2) with the SE actually used for the CI, and needs k >= 3.
    """
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    y, v = _arrays(y, v)
    k = len(y)
    if method.upper() == "DL":
        t2 = _tau2_dl(y, v)
    elif method.upper() == "REML":
        t2 = _tau2_reml(y, v)
    else:
        raise ValueError("method must be 'REML' or 'DL'")
    w0 = 1 / v
    mu0 = np.sum(w0 * y) / np.sum(w0)
    q = float(np.sum(w0 * (y - mu0) ** 2))
    q_p = float(stats.chi2.sf(q, k - 1))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    w = 1 / (v + t2)
    mu = float(np.sum(w * y) / np.sum(w))
    if hksj:
        s2 = float(np.sum(w * (y - mu) ** 2) / ((k - 1) * np.sum(w)))
        se = math.sqrt(max(s2, 1 / np.sum(w)))  # truncated HKSJ: never narrower than the Wald SE
        crit = float(stats.t.ppf(0.5 + level / 2, k - 1))
    else:
        se = math.sqrt(1 / np.sum(w))
        crit = float(stats.norm.ppf(0.5 + level / 2))
    pi = None
    if k >= 3:
        tq = float(stats.t.ppf(0.5 + level / 2, k - 2))
        h = tq * math.sqrt(t2 + se**2)
        pi = (mu - h, mu + h)
    return MetaResult(k, mu, se, (mu - crit * se, mu + crit * se), t2, i2, q, q_p, pi, f"{method.upper()}{'+HKSJ' if hksj else ''}")


def meta_regression(y: Sequence[float], v: Sequence[float], x: Sequence[float], level: float = 0.95) -> dict:
    """Mixed-effects meta-regression y = b0 + b1 x with method-of-moments tau^2 and a truncated Knapp-Hartung t interval (scale factor >= 1)."""
    y, v = _arrays(y, v)
    x = np.asarray(x, dtype=float)
    if x.shape != y.shape or not np.all(np.isfinite(x)):
        raise ValueError("x must be finite and match y")
    k = len(y)
    if k < 3:
        raise ValueError("need at least three studies for a meta-regression")
    if np.ptp(x) == 0:
        raise ValueError("x has no variation")
    X = np.column_stack([np.ones(k), x])

    def wls(w):
        W = np.diag(w)
        cov = np.linalg.inv(X.T @ W @ X)
        b = cov @ X.T @ W @ y
        return b, cov

    w0 = 1 / v
    b0, _ = wls(w0)
    resid = y - X @ b0
    qe = float(np.sum(w0 * resid**2))
    W0 = np.diag(w0)
    P = W0 - W0 @ X @ np.linalg.inv(X.T @ W0 @ X) @ X.T @ W0
    t2 = max(0.0, (qe - (k - 2)) / float(np.trace(P)))
    w = 1 / (v + t2)
    b, cov = wls(w)
    r = y - X @ b
    s2 = float(np.sum(w * r**2) / (k - 2))
    cov_kh = cov * max(s2, 1.0)
    se = np.sqrt(np.diag(cov_kh))
    crit = float(stats.t.ppf(0.5 + level / 2, k - 2))
    p = 2 * stats.t.sf(abs(b[1] / se[1]), k - 2)
    return {
        "k": k,
        "intercept": float(b[0]),
        "slope": float(b[1]),
        "slope_se": float(se[1]),
        "slope_ci": (float(b[1] - crit * se[1]), float(b[1] + crit * se[1])),
        "slope_p": float(p),
        "tau2": float(t2),
        "qe": qe,
        "method": "MM tau2 + Knapp-Hartung",
    }


def subgroup_test(y: Sequence[float], v: Sequence[float], group: Sequence, method: str = "REML") -> dict:
    """Pooled effect per group (random effects within groups) and a Wald test of the difference."""
    y, v = _arrays(y, v)
    g = np.asarray(group)
    levels = list(dict.fromkeys(g.tolist()))
    if len(levels) != 2:
        raise ValueError("subgroup_test needs exactly two groups")
    out = {}
    for lev in levels:
        m = g == lev
        if m.sum() < 2:
            raise ValueError(f"group {lev!r} has fewer than two studies")
        out[str(lev)] = random_effects(y[m], v[m], method=method, hksj=False).to_dict()
    a, b = (out[str(lev)] for lev in levels)
    d = a["mu"] - b["mu"]
    se = math.hypot(a["se"], b["se"])
    return {"groups": out, "difference": d, "se": se, "p": float(2 * stats.norm.sf(abs(d / se)))}
