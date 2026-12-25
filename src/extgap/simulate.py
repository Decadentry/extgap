"""Simulated literatures: how large do reported internal-external gaps look when nothing shifts?

Each simulated study has a dataset of size N, an internal test set (``test_frac`` of N) and
an external test set. It tries K model configurations, reports the one with the best
internal-test accuracy (test-set model selection), and is published only if that internal
accuracy reaches a threshold (publication selection). The external test of the chosen model
is honest. With ``shift = 0`` every reported gap is pure selection plus noise.

Per-case correctness of the K configurations is correlated through a Gaussian copula with
correlation ``rho`` (configurations trained on the same data err on many of the same cases).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["LiteratureConfig", "review_size_sampler", "simulate_literature", "summarise_by_size", "selection_bias_exact"]


REVIEW_SIZE_QUANTILES = (
    (0.0, 100.0), (0.0535, 100.0), (0.107, 137.0), (0.1605, 180.0), (0.214, 200.0),
    (0.25, 425.0), (0.5, 1200.0), (0.75, 6400.0), (1.0, 56340.0),
)


def review_size_sampler(quantiles: tuple[tuple[float, float], ...] = REVIEW_SIZE_QUANTILES) -> Callable[[np.random.Generator, int], np.ndarray]:
    """Dataset sizes drawn from a piecewise log-linear quantile function through given quantiles.

    Defaults reproduce the summary statistics reported for 112 studies by Zhu et al. (BMC Med Inform
    Decis Mak 2026, Table 5): range 100-56,340, median 1,200, IQR 425-6,400, 21.4% of studies below
    200 cases with median 137 and IQR 100-180 within that group. The shape between these points
    (log-linear interpolation) is an assumption, not their data.
    """
    qs = np.array([q for q, _ in quantiles], dtype=float)
    vals = np.log(np.array([v for _, v in quantiles], dtype=float))
    if qs[0] != 0 or qs[-1] != 1 or np.any(np.diff(qs) <= 0) or np.any(np.diff(vals) < 0):
        raise ValueError("quantiles must start at 0, end at 1 and be non-decreasing")

    def draw(rng: np.random.Generator, n: int) -> np.ndarray:
        u = rng.random(n)
        return np.round(np.exp(np.interp(u, qs, vals))).astype(int)

    return draw


@dataclass
class LiteratureConfig:
    n_studies: int = 2000
    p_mean: float = 0.88
    p_sd: float = 0.05
    test_frac: float = 0.2
    ext_ratio: float = 1.0
    min_test: int = 20
    k_configs: int = 1
    rho: float = 0.8
    cfg_sd: float = 0.0
    shift: float = 0.0
    shift_size_coef: float = 0.0
    pub_threshold: float | None = None
    seed: int = 0


def _true_p(rng: np.random.Generator, cfg: LiteratureConfig, n: int) -> np.ndarray:
    # Beta with the requested mean and sd
    m, s = cfg.p_mean, cfg.p_sd
    if not 0 < m < 1 or s <= 0 or s * s >= m * (1 - m):
        raise ValueError("invalid p_mean / p_sd")
    c = m * (1 - m) / (s * s) - 1
    return rng.beta(m * c, (1 - m) * c, n)


def _selected_internal(rng: np.random.Generator, p_k: np.ndarray, n_test: int, rho: float) -> tuple[int, float]:
    """Return (index of best config, its observed internal accuracy)."""
    k = len(p_k)
    if k == 1:
        return 0, rng.binomial(n_test, p_k[0]) / n_test
    thr = stats.norm.ppf(p_k)  # per-config threshold
    z = rng.standard_normal(n_test)[:, None]
    e = rng.standard_normal((n_test, k))
    lat = math.sqrt(rho) * z + math.sqrt(1 - rho) * e
    acc = (lat < thr[None, :]).mean(axis=0)
    j = int(np.argmax(acc))
    return j, float(acc[j])


def simulate_literature(cfg: LiteratureConfig, size_sampler: Callable[[np.random.Generator, int], np.ndarray] | None = None) -> pd.DataFrame:
    """Simulate ``cfg.n_studies`` studies; returns one row per study (published or not).

    True external accuracy = true internal accuracy - shift - shift_size_coef / sqrt(N).
    """
    if cfg.k_configs < 1:
        raise ValueError("k_configs must be >= 1")
    if not 0 <= cfg.rho < 1:
        raise ValueError("rho must be in [0, 1)")
    if not 0 < cfg.test_frac < 1:
        raise ValueError("test_frac must be in (0, 1)")
    rng = np.random.default_rng(cfg.seed)
    size_sampler = size_sampler or review_size_sampler()
    N = size_sampler(rng, cfg.n_studies)
    p = _true_p(rng, cfg, cfg.n_studies)
    rows = []
    for i in range(cfg.n_studies):
        n_int = max(cfg.min_test, int(round(cfg.test_frac * N[i])))
        n_ext = max(cfg.min_test, int(round(cfg.ext_ratio * n_int)))
        p_k = np.clip(p[i] + rng.normal(0, cfg.cfg_sd, cfg.k_configs), 0.01, 0.999) if cfg.cfg_sd > 0 else np.full(cfg.k_configs, p[i])
        j, est_int = _selected_internal(rng, p_k, n_int, cfg.rho)
        p_ext = float(np.clip(p_k[j] - cfg.shift - cfg.shift_size_coef / math.sqrt(N[i]), 0.001, 0.999))
        est_ext = rng.binomial(n_ext, p_ext) / n_ext
        published = True if cfg.pub_threshold is None else est_int >= cfg.pub_threshold
        rows.append((N[i], n_int, n_ext, p_k[j], p_ext, est_int, est_ext, published))
    df = pd.DataFrame(rows, columns=["N", "n_int", "n_ext", "true_int", "true_ext", "est_int", "est_ext", "published"])
    df["abs_gap"] = df.est_int - df.est_ext
    df["rel_drop"] = 1 - df.est_ext / df.est_int
    df["true_gap"] = df.true_int - df.true_ext
    return df


def summarise_by_size(df: pd.DataFrame, small: int = 200, large: int = 1000, published_only: bool = True) -> dict:
    """Median and mean gaps (absolute points and relative %) for small (<small) and large (>large) datasets."""
    d = df[df.published] if published_only else df
    out = {"n_published": int(len(d)), "n_total": int(len(df))}
    for name, m in (("all", np.ones(len(d), bool)), ("small", d.N.values < small), ("large", d.N.values > large)):
        sub = d[m]
        if len(sub) == 0:
            out[name] = None
            continue
        out[name] = {
            "n": int(len(sub)),
            "median_abs_gap_pts": float(100 * sub.abs_gap.median()),
            "mean_abs_gap_pts": float(100 * sub.abs_gap.mean()),
            "median_rel_drop_pct": float(100 * sub.rel_drop.median()),
            "mean_rel_drop_pct": float(100 * sub.rel_drop.mean()),
            "mean_true_gap_pts": float(100 * sub.true_gap.mean()),
            "share_gap_positive": float((sub.abs_gap > 0).mean()),
        }
    return out


def selection_bias_exact(p: float, n_test: int, k: int) -> float:
    """Expected optimism E[max_k acc_k] - p for k INDEPENDENT configurations of equal true accuracy.

    Exact from the binomial distribution (rho = 0 gives the upper bound of the copula model).
    """
    if k < 1 or n_test < 1 or not 0 < p < 1:
        raise ValueError("need k >= 1, n_test >= 1, 0 < p < 1")
    x = np.arange(n_test + 1)
    cdf = stats.binom.cdf(x, n_test, p)
    cdf_prev = np.concatenate([[0.0], cdf[:-1]])
    pmf_max = cdf**k - cdf_prev**k
    return float(np.sum(pmf_max * x / n_test) - p)
