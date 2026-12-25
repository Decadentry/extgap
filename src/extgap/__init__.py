"""extgap: estimate, pool and plan internal-to-external performance gaps of clinical AI models.

Research and education use only; not a medical device.
"""

from .gaps import Gap, auroc_gap, bootstrap_gap, hanley_mcneil_se, mean_gap, proportion_gap, wilson_interval
from .meta import meta_regression, random_effects, subgroup_test
from .plan import gap_halfwidth, n_ext_for_halfwidth, n_ext_for_power, power_proportion_gap
from .simulate import LiteratureConfig, review_size_sampler, selection_bias_exact, simulate_literature, summarise_by_size

__version__ = "1.0.0"

__all__ = [
    "Gap", "auroc_gap", "bootstrap_gap", "hanley_mcneil_se", "mean_gap", "proportion_gap", "wilson_interval",
    "meta_regression", "random_effects", "subgroup_test",
    "gap_halfwidth", "n_ext_for_halfwidth", "n_ext_for_power", "power_proportion_gap",
    "LiteratureConfig", "review_size_sampler", "selection_bias_exact", "simulate_literature", "summarise_by_size",
]
