import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from extgap.gaps import (
    absolute_to_relative,
    auroc_gap,
    bootstrap_gap,
    hanley_mcneil_se,
    mean_gap,
    proportion_gap,
    relative_to_absolute,
    wilson_interval,
)


def test_wilson_newcombe_example():
    lo, hi = wilson_interval(81, 263)
    assert lo == pytest.approx(0.2553, abs=1e-4)
    assert hi == pytest.approx(0.3662, abs=1e-4)


def test_newcombe_method10_example():
    # Newcombe (1998) Stat Med, example 56/70 vs 48/80: 0.0524 to 0.3339
    g = proportion_gap(56, 70, 48, 80)
    assert g.abs_gap == pytest.approx(0.2)
    assert g.abs_ci[0] == pytest.approx(0.0524, abs=1e-4)
    assert g.abs_ci[1] == pytest.approx(0.3339, abs=1e-4)


def test_logit_gap_matches_log_odds_ratio():
    g = proportion_gap(90, 100, 80, 100)
    assert g.logit_gap == pytest.approx(math.log((90 / 10) / (80 / 20)))
    assert g.logit_se == pytest.approx(math.sqrt(1 / 90 + 1 / 10 + 1 / 80 + 1 / 20))
    assert g.rel_drop == pytest.approx(1 - 0.8 / 0.9)
    assert g.rel_ci[0] < g.rel_drop < g.rel_ci[1]


def test_zero_cells_and_input_checks():
    g = proportion_gap(20, 20, 15, 20)
    assert math.isfinite(g.logit_gap) and math.isfinite(g.rel_ci[0])
    with pytest.raises(ValueError):
        proportion_gap(21, 20, 1, 20)
    with pytest.raises(ValueError):
        proportion_gap(1, 0, 1, 20)


def test_hanley_mcneil_known_value():
    # Hanley & McNeil (1982): AUC 0.8 with 50/50 gives SE about 0.0445
    assert hanley_mcneil_se(0.8, 50, 50) == pytest.approx(0.0445, abs=5e-4)
    with pytest.raises(ValueError):
        hanley_mcneil_se(1.0, 10, 10)


def test_auroc_gap_signs():
    g = auroc_gap(0.92, 100, 200, 0.85, 80, 160)
    assert g.abs_gap == pytest.approx(0.07)
    assert g.abs_ci[0] < 0.07 < g.abs_ci[1]
    assert g.logit_gap > 0


def test_mean_gap_welch():
    g = mean_gap(0.90, 0.05, 50, 0.85, 0.08, 40, metric="dice")
    assert g.abs_gap == pytest.approx(0.05)
    assert g.abs_ci[0] > 0
    with pytest.raises(ValueError):
        mean_gap(0.9, 0.1, 1, 0.8, 0.1, 10)


def test_bootstrap_gap_auroc_and_groups():
    rng = np.random.default_rng(1)
    yi = rng.integers(0, 2, 300)
    si = yi + rng.normal(0, 0.8, 300)
    ye = rng.integers(0, 2, 300)
    se = ye + rng.normal(0, 1.2, 300)
    g = bootstrap_gap(roc_auc_score, yi, si, ye, se, n_boot=300, seed=2, name="auroc")
    assert g.internal == pytest.approx(roc_auc_score(yi, si))
    assert g.abs_ci[0] < g.abs_gap < g.abs_ci[1]
    groups = np.repeat(np.arange(100), 3)
    g2 = bootstrap_gap(roc_auc_score, yi, si, ye, se, n_boot=200, seed=2, groups_int=groups, groups_ext=groups)
    assert g2.abs_gap == pytest.approx(g.abs_gap)
    with pytest.raises(ValueError):
        bootstrap_gap(roc_auc_score, yi, si[:-1], ye, se)


def test_conversions():
    assert relative_to_absolute(0.05, 0.9) == pytest.approx(0.045)
    assert absolute_to_relative(0.045, 0.9) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        absolute_to_relative(0.1, 0)
