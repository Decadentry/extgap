# extgap

[![tests](https://github.com/Decadentry/extgap/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/extgap/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25639619.svg)](https://doi.org/10.5281/zenodo.25639619)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**Estimate, pool and plan internal-to-external performance gaps of clinical AI models, and see how
much of a reported gap can appear with no distribution shift at all.**

Research and education use only. Not a medical device.

Reviews of dental AI now quote the drop from internal to external validation as a headline number.
Zhu et al. reviewed 112 Transformer studies in dentistry
([BMC Med Inform Decis Mak 2026, doi:10.1186/s12911-026-03627-6](https://doi.org/10.1186/s12911-026-03627-6)):
34 reported any external validation; the abstract describes a 5-8% gap between internal and external
validation (metric and scale not stated), and the discussion a 12.3% median drop in external
validation for small datasets (<200 cases) against 4.7% for large datasets (cut-off not stated).
extgap gives the pieces needed to read and report such numbers: a gap with an interval on a stated
scale, pooling across studies with heterogeneity, external test-set planning, and simulations of
how test-set model selection and publication selection create gaps when nothing changes between sites.

## Install and quick start

```bash
pip install git+https://github.com/Decadentry/extgap
extgap gap --internal 182/200 --external 166/200          # accuracy 0.91 -> 0.83
extgap auroc --internal 0.93 --internal-pos 60 --internal-neg 140 --external 0.86 --external-pos 50 --external-neg 150
extgap plan --p-int 0.90 --n-int 400 --p-ext 0.85 --power 0.8
extgap simulate --studies 2000 --k 20 --pub-threshold 0.85
extgap meta examples/studies.csv                           # columns y,v or k_int,n_int,k_ext,n_ext (+ optional x)
```

```python
from extgap import proportion_gap, random_effects, meta_regression, n_ext_for_halfwidth
g = proportion_gap(182, 200, 166, 200)
g.abs_gap, g.abs_ci      # 0.08 (8 percentage points), Newcombe interval
g.rel_drop, g.rel_ci     # 8.8% of the internal value
g.logit_gap, g.logit_se  # scale used for pooling
```

## What it does

| Module | Contents |
|---|---|
| `extgap.gaps` | absolute gap, relative drop and logit gap with intervals: proportions (Newcombe hybrid score, Katz log ratio, Wald log odds ratio), AUROC (Hanley-McNeil), per-case means such as Dice (Welch), patient-clustered percentile bootstrap from raw predictions |
| `extgap.meta` | random-effects pooling (DerSimonian-Laird, REML), Hartung-Knapp-Sidik-Jonkman intervals, prediction intervals, one-covariate meta-regression, two-group subgroup test |
| `extgap.plan` | external test size for a target interval half-width or power, given the internal test set |
| `extgap.simulate` | simulated literatures: K configurations compared on the internal test set (correlated errors), a publication threshold, dataset sizes matched to the review's median and IQR, optional true shift; exact optimism for independent configurations |
| `extgap.heart` | loader for the four-centre UCI Heart Disease data used in the real-data demonstration |

All gaps are internal minus external (positive = worse externally). A "5% gap" is ambiguous: at an
internal accuracy of 0.90 it is either 5 percentage points or a 5% relative drop (4.5 points).
extgap always reports both. `examples/studies.csv` holds made-up numbers for trying the CLI; it is not real study data.

Interval notes: the HKSJ interval and the Knapp-Hartung meta-regression interval are the truncated
variants (never narrower than the Wald interval); the prediction interval uses t(k-2) and
sqrt(tau^2 + SE^2) with that SE; relative-drop intervals add 0.5 to successes and failures when a
proportion is 0 or 1; planning uses the anticipated proportions without rounding.

## Results

All numbers below are in `results/review_sim.json` and `results/heart.json`
(`python experiments/run_review_sim.py`, about 30 s; `python scripts/download_heart.py` then
`python experiments/run_heart.py`, about 8 min on 2 CPU cores).

### 1. Gaps with no distribution shift (simulation)

Settings: 4,000 studies per scenario; true accuracy Beta with mean 0.88 (SD 0.05); dataset sizes
from a piecewise log-linear quantile function through the review's reported size statistics (range
100-56,340, median 1,200, IQR 425-6,400, 21.4% below 200 cases with median 137 and IQR 100-180;
achieved in 200,000 draws: median 1,196, IQR 426-6,427, 21.2% below 200); internal test 20% of the
dataset (at least 20 cases); external test of the same size; "large" taken as >1000 cases (the
review does not state its cut-off). Only dataset size is matched to the review; accuracy level,
selection mechanisms and the metric (accuracy, relative drop) are assumptions, whereas the review's
drops pool mixed metrics. True internal and external accuracy are equal unless a shift is stated.
Median relative drop of the published studies:

| Scenario | small (<200) | large (>1000) |
|---|---|---|
| no selection | 0.00% | 0.00% |
| publication threshold 0.85 only (k = 1) | 0.00% (mean 2.16%) | 0.04% (mean 0.13%) |
| 5 configurations compared on the internal test (rho 0.8) + threshold 0.85 | 5.00% | 0.67% |
| 20 configurations (rho 0.8) + threshold 0.85 | 5.80% | 1.08% |
| 20 configurations (rho 0.5), no threshold | 7.41% | 1.34% |
| true shift 0.04 only | 4.76% | 4.55% |
| true shift 0.6/sqrt(N) only | 5.56% | 0.69% |
| true shift 0.04 + 20 configurations + threshold 0.85 | 10.34% | 5.46% |
| higher accuracy (mean 0.95, SD 0.03), 20 configurations, no threshold | 2.86% | 0.70% |
| *Zhu et al. 2026, reported* | *12.3%* | *4.7%* |

![simulation](docs/figures/review_sim.png)

Reading: with no shift at all, comparing configurations on a small internal test set (and
publishing good internal results) gives small-dataset studies a median drop of about 3-8% and
large-dataset studies about 0.5-1.3% in this model (about 3% vs 0.7% when true accuracy is near
0.95, closer to the review's reported medians). A common true shift of 4 points plus this selection
gives 10.3% vs 5.5%, of a similar order to the review's numbers. A size-dependent true shift also produces a small-vs-large difference.
The summary numbers alone therefore cannot tell whether small datasets generalise worse or only
look better internally. Exact optimism of the best of k independent configurations at true accuracy
0.88 is +11.0 points with 20 test cases and k = 20, +3.8 with 240 cases, +1.7 with 1,280 cases.

Medians of small test sets are coarse: the 0.00% rows are exact ties at zero, and the means are in
the JSON file (no Monte Carlo SEs are reported; 4,000 studies per scenario). The simulation is a model with stated assumptions (selection on accuracy, correlated
configurations, a fixed publication threshold); it is not a re-analysis of the 112 studies, whose
study-level internal/external pairs are not tabulated in the review.

### 2. Real multi-centre data: UCI Heart Disease (four centres)

Logistic regression trained at Cleveland, internal test 91 patients (stratified), external centres
whole (bootstrap 2,000; percentile 95% intervals):

| External centre | n | prevalence | AUROC | AUROC gap (95% CI) | accuracy gap (95% CI) | observed - predicted risk |
|---|---|---|---|---|---|---|
| internal (Cleveland) | 91 | 0.46 | 0.897 | | | -0.008 |
| Hungary | 294 | 0.36 | 0.871 | 0.025 (-0.054 to 0.101) | 0.021 (-0.073 to 0.111) | -0.068 |
| VA Long Beach | 200 | 0.75 | 0.735 | 0.162 (0.064 to 0.262) | 0.084 (-0.018 to 0.176) | 0.038 |
| Switzerland | 123 | 0.94 | 0.762 | 0.135 (-0.031 to 0.300) | 0.084 (-0.022 to 0.190) | 0.247 |

A random forest gave AUROC gaps of -0.010, 0.149 and 0.064 (see JSON). Accuracy at a 0.5 cut-off
mixes discrimination with prevalence and calibration differences between centres (prevalence 0.36
to 0.94).

- **Pairs of centres** (logistic, 50 splits each, training at Cleveland, Hungary or VA): gaps range
  from -0.200 (trained at VA, tested in Hungary) to 0.169 (trained in Hungary, tested at VA).
  Pooled logit-AUROC gap 0.26 (95% CI -0.41 to 0.93), I^2 0.74, prediction interval -1.61 to 2.13.
  A single "the gap" hides that the sign depends on the pair. This pooling is illustrative only:
  the pairs share centres (the three pairs from one training centre share the same internal AUROC),
  and each pair's variance is a single-split Hanley-McNeil variance with expected test counts,
  while its AUROCs are means over 50 splits.
- **Gap vs training size** (Cleveland; internal test of 91 patients redrawn in each of 200 splits;
  external = mean of the Hungary and VA AUROCs): the mean AUROC gap grows from 0.049 with 30
  training patients to 0.065 with 212, because internal AUROC improves faster (0.816 to 0.872) than
  external (0.767 to 0.807). In this example more data did not shrink
  the gap.
- **Test-set model selection** (20 configurations: 10 logistic penalties, 10 random forests; 100
  splits): choosing the best configuration on a 30-patient internal test raises its internal AUROC
  by 0.023 over the average configuration while its external AUROC is unchanged (0.811 vs 0.811), so
  the reported gap rises from 0.076 to 0.098. With a 91-patient internal test the optimism is 0.016.

![learning curve](docs/figures/heart_learning_curve.png)

## Comparison with the source paper

extgap does not re-analyse the review's 112 studies (their internal/external pairs are not given
per study) and does not test Transformer models. It uses the review's reported dataset sizes and
drops as inputs to a stated simulation model, and shows on public multi-centre data what a gap with
an interval looks like. It does not contradict the review's conclusion that external, multi-centre
validation is needed; it adds that gaps should be reported with their scale, interval and the way
the internal result was chosen, and pooled with heterogeneity rather than summarised as a single range.

## Limitations

- The real-data demonstration is tabular cardiology data, not dental images. A public two-hospital
  dental panoramic dataset (PanoraDent, CC BY 4.0) was planned, but its host serves a browser check
  to scripted downloads; an image demonstration is planned for a later version.
- Simulation results depend on assumed selection mechanisms, accuracy distribution and the
  log-normal size model.
- The comparison with the review uses its published summary numbers only; its drops mix metrics
  and scales, and it is not stated whether they cover only the 34 externally validated studies.
- Interval methods assume independent internal and external test sets and, for Hanley-McNeil,
  the usual binormal-type approximation; use `bootstrap_gap` with patient ids when cases cluster.
- Meta-analytic pooling of gaps assumes independent studies.

## Intended use

Methods research, teaching, planning and reporting of validation studies. Not for clinical
decisions about individual patients.

## Data

UCI Heart Disease: Janosi A, Steinbrunn W, Pfisterer M, Detrano R (1989), UCI Machine Learning
Repository, [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X), CC BY 4.0. Downloaded by
`scripts/download_heart.py`, never redistributed. Original study: Detrano et al., Am J Cardiol 1989.

## How to cite

Please cite the software and the source review:

Boustani Hezarani H. extgap: estimate, pool and plan internal-to-external performance gaps of
clinical AI models (version 1.0.0). Zenodo; 2026. doi:[10.5281/zenodo.25639619](https://doi.org/10.5281/zenodo.25639619)
(all versions: [10.5281/zenodo.25639618](https://doi.org/10.5281/zenodo.25639618)).
Technical note: doi:[10.5281/zenodo.25639665](https://doi.org/10.5281/zenodo.25639665).


Zhu X, Zhou M, Shimogishi M, Marukawa E, Zhu X. Transformer-based models in dentistry: a systematic
review. BMC Med Inform Decis Mak. 2026;26. doi:10.1186/s12911-026-03627-6

## Acknowledgement

extgap was written independently, motivated by the systematic review of Zhu et al. (2026); the
review's authors are not involved and have not endorsed this software. Licence: MIT,
copyright Hossein Boustani Hezarani / Decadentry.
