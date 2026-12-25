import numpy as np
import pytest

from extgap.plan import auroc_gap_halfwidth, gap_halfwidth, n_ext_for_halfwidth, n_ext_for_power, power_proportion_gap
from extgap.simulate import LiteratureConfig, review_size_sampler, selection_bias_exact, simulate_literature, summarise_by_size


def test_size_sampler_matches_median_and_bounds():
    rng = np.random.default_rng(0)
    n = review_size_sampler()(rng, 20000)
    assert n.min() >= 100 and n.max() <= 56340
    assert np.median(n) == pytest.approx(1200, rel=0.03)
    assert np.quantile(n, 0.25) == pytest.approx(425, rel=0.03)
    assert np.quantile(n, 0.75) == pytest.approx(6400, rel=0.03)
    assert (n < 200).mean() == pytest.approx(0.214, abs=0.01)


def test_no_selection_no_shift_is_unbiased():
    df = simulate_literature(LiteratureConfig(n_studies=3000, k_configs=1, seed=1))
    assert abs(df.abs_gap.mean()) < 0.004
    assert (df.true_gap == 0).all()


def test_selection_creates_gap_larger_for_small_data():
    df = simulate_literature(LiteratureConfig(n_studies=3000, k_configs=20, rho=0.5, seed=2))
    s = summarise_by_size(df)
    assert s["small"]["mean_abs_gap_pts"] > s["large"]["mean_abs_gap_pts"] > 0
    assert s["small"]["mean_true_gap_pts"] == 0


def test_publication_threshold_filters():
    df = simulate_literature(LiteratureConfig(n_studies=1000, pub_threshold=0.9, seed=3))
    assert (df[df.published].est_int >= 0.9).all()
    assert summarise_by_size(df)["n_published"] < 1000


def test_true_shift_passes_through():
    df = simulate_literature(LiteratureConfig(n_studies=2000, shift=0.05, seed=4))
    assert df.abs_gap.mean() == pytest.approx(0.05, abs=0.006)


def test_selection_bias_exact_vs_simulation():
    exact = selection_bias_exact(0.85, 50, 10)
    rng = np.random.default_rng(5)
    sims = rng.binomial(50, 0.85, (40000, 10)).max(axis=1) / 50 - 0.85
    assert exact == pytest.approx(sims.mean(), abs=0.002)
    assert selection_bias_exact(0.85, 50, 1) == pytest.approx(0.0, abs=1e-12)


def test_config_validation():
    with pytest.raises(ValueError):
        simulate_literature(LiteratureConfig(n_studies=5, rho=1.0))
    with pytest.raises(ValueError):
        simulate_literature(LiteratureConfig(n_studies=5, k_configs=0))


def test_planning_monotone_and_consistent():
    n = n_ext_for_halfwidth(0.9, 2000, 0.85, 0.04)
    assert n is not None
    assert gap_halfwidth(0.9, 2000, 0.85, n) <= 0.04 < gap_halfwidth(0.9, 2000, 0.85, n - 1) + 1e-9
    assert n_ext_for_halfwidth(0.9, 50, 0.85, 0.02) is None
    m = n_ext_for_power(0.9, 400, 0.85, power=0.8)
    assert power_proportion_gap(0.9, 400, 0.85, m) >= 0.8 > power_proportion_gap(0.9, 400, 0.85, m - 1)
    assert power_proportion_gap(0.9, 100, 0.85, 100) < power_proportion_gap(0.9, 1000, 0.85, 1000)
    assert auroc_gap_halfwidth(0.9, 100, 100, 0.85, 100, 100) > 0


def test_review_fixes_regressions():
    from extgap.gaps import bootstrap_gap, mean_gap, proportion_gap
    g = proportion_gap(50, 50, 50, 50)
    assert g.rel_ci[1] - g.rel_ci[0] > 0
    assert n_ext_for_halfwidth(0.94, 588, 0.93, 0.0767) == min(n for n in range(2, 200) if gap_halfwidth(0.94, 588, 0.93, n) <= 0.0767)
    with pytest.raises(ValueError):
        mean_gap(0.0, 0.1, 30, 0.1, 0.1, 30)
    y = np.array([0, 1] * 20)
    out = bootstrap_gap(lambda a, b: 0.0, y, y, y, y, n_boot=50)
    assert np.isnan(out.rel_ci[0])
    with pytest.raises(ValueError):
        n_ext_for_power(0.9, 100, 0.9)
