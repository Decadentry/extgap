import numpy as np
import pytest
from statsmodels.stats.meta_analysis import combine_effects

from extgap.meta import meta_regression, random_effects, subgroup_test

Y = np.array([-0.3, -0.1, 0.2, 0.5, 0.1])
V = np.array([0.04, 0.03, 0.05, 0.06, 0.02])


def test_dl_matches_statsmodels():
    r = random_effects(Y, V, method="DL", hksj=False)
    sm = combine_effects(Y, V, method_re="dl")
    assert r.mu == pytest.approx(sm.mean_effect_re, rel=1e-8)
    assert r.tau2 == pytest.approx(sm.tau2, rel=1e-8)
    assert r.se == pytest.approx(sm.sd_eff_w_re, rel=1e-8)


def test_reml_close_to_dl_and_hksj_not_narrower():
    r = random_effects(Y, V, method="REML", hksj=True)
    w = random_effects(Y, V, method="REML", hksj=False)
    assert r.ci[1] - r.ci[0] >= w.ci[1] - w.ci[0]
    assert abs(r.tau2 - random_effects(Y, V, method="DL").tau2) < 0.02
    assert r.pi[0] < r.ci[0] and r.pi[1] > r.ci[1]


def test_homogeneous_gives_zero_tau2():
    r = random_effects([0.1, 0.1, 0.1], [0.01, 0.02, 0.03])
    assert r.tau2 == pytest.approx(0.0, abs=1e-8)
    assert r.i2 == 0.0


def test_meta_regression_recovers_slope():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 4, 40)
    v = np.full(40, 0.002)
    y = 0.3 - 0.05 * x + rng.normal(0, np.sqrt(v))
    out = meta_regression(y, v, x)
    assert out["slope_ci"][0] < -0.05 < out["slope_ci"][1]
    with pytest.raises(ValueError):
        meta_regression(y, v, np.ones(40))


def test_subgroup_and_errors():
    out = subgroup_test(Y, V, ["a", "a", "b", "b", "b"])
    assert set(out["groups"]) == {"a", "b"}
    with pytest.raises(ValueError):
        random_effects([0.1], [0.01])
    with pytest.raises(ValueError):
        random_effects([0.1, 0.2], [0.01, 0.0])
    with pytest.raises(ValueError):
        random_effects(Y, V, method="PM")
