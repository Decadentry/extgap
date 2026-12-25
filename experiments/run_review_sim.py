"""E1-E2: how much internal-external gap appears with NO distribution shift?

Dataset sizes matched to the summary statistics reported by Zhu et al. (BMC Med Inform Decis Mak 2026;
median 1200, IQR 425-6400, range 100-56,340) and compared with their reported median drops
(12.3% for small vs 4.7% for large datasets). Writes results/review_sim.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from extgap.simulate import LiteratureConfig, selection_bias_exact, simulate_literature, summarise_by_size

OUT = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    t0 = time.time()
    res = {"settings": {"n_studies": 4000, "p_mean": 0.88, "p_sd": 0.05, "test_frac": 0.2, "ext_ratio": 1.0, "min_test": 20,
                        "small": "<200", "large": ">1000", "seed": 2026},
           "review_reported": {"median_drop_small_pct": 12.3, "median_drop_large_pct": 4.7, "overall_gap_text": "5-8%"}}
    grid = []
    for k in (1, 5, 20):
        for rho in (0.5, 0.8, 0.95):
            if k == 1 and rho != 0.8:
                continue
            for pub in (None, 0.85, 0.90):
                cfg = LiteratureConfig(n_studies=4000, k_configs=k, rho=rho, pub_threshold=pub, seed=2026)
                s = summarise_by_size(simulate_literature(cfg))
                grid.append({"k": k, "rho": rho, "pub_threshold": pub, **s})
                print(f"k={k} rho={rho} pub={pub}: small {s['small']['median_rel_drop_pct']:.2f}% large {s['large']['median_rel_drop_pct']:.2f}%", flush=True)
    res["no_shift_grid"] = grid
    # contrast: true shifts
    contrast = []
    for name, kw in (("constant shift 0.04", {"shift": 0.04}),
                     ("size-dependent shift 0.6/sqrt(N)", {"shift_size_coef": 0.6}),
                     ("constant 0.04 + k=20 rho=0.8 + pub 0.85", {"shift": 0.04, "k_configs": 20, "rho": 0.8, "pub_threshold": 0.85})):
        cfg = LiteratureConfig(n_studies=4000, seed=2026, **kw)
        contrast.append({"scenario": name, **summarise_by_size(simulate_literature(cfg))})
    res["shift_contrast"] = contrast
    # sensitivity: higher accuracy, closer to the review's reported medians (ACC ~0.96)
    hi = []
    for k, pub in ((1, None), (20, None), (20, 0.95)):
        cfg = LiteratureConfig(n_studies=4000, p_mean=0.95, p_sd=0.03, k_configs=k, rho=0.8, pub_threshold=pub, seed=2026)
        hi.append({"p_mean": 0.95, "p_sd": 0.03, "k": k, "rho": 0.8, "pub_threshold": pub, **summarise_by_size(simulate_literature(cfg))})
    res["high_accuracy_sensitivity"] = hi
    import numpy as np

    from extgap.simulate import review_size_sampler
    n = review_size_sampler()(np.random.default_rng(1), 200_000)
    res["achieved_size_quantiles"] = {"min": int(n.min()), "q1": float(np.quantile(n, 0.25)), "median": float(np.median(n)),
                                      "q3": float(np.quantile(n, 0.75)), "max": int(n.max()), "share_below_200": float((n < 200).mean())}
    # exact optimism for independent configurations (upper bound of the copula model)
    res["exact_optimism_independent_pts"] = {
        f"n_test={n}": {f"k={k}": round(100 * selection_bias_exact(0.88, n, k), 3) for k in (1, 2, 5, 20, 100)} for n in (20, 27, 40, 100, 240, 1280)
    }
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(exist_ok=True)
    (OUT / "review_sim.json").write_text(json.dumps(res, indent=2))
    print(f"done in {res['runtime_s']} s")


if __name__ == "__main__":
    main()
