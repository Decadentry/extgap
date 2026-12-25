# extgap: specification

## Problem
Systematic reviews of dental AI now report the gap between internal and external validation as a
headline number. Zhu et al. (BMC Med Inform Decis Mak 2026, doi:10.1186/s12911-026-03627-6) reviewed
112 Transformer studies in dentistry: 34 reported any external validation, they describe a 5-8%
performance gap between internal and external validation, and a 12.3% median drop for small
datasets (<200 cases) against 4.7% for large ones. Such numbers are hard to read because
(1) "%" can mean percentage points or a relative drop, (2) single studies rarely give an interval
for the gap, (3) gaps are not pooled with between-study heterogeneity, and (4) part of an observed
gap can come from how internal results are produced (configurations compared on the internal test
set, publication of good internal results) rather than from a change between sites.

## What extgap adds
- `gaps`: absolute gap, relative drop and logit gap with intervals for proportions (Newcombe
  hybrid score, Katz log ratio, Wald log odds ratio), AUROC (Hanley-McNeil), per-case means such as
  Dice (Welch), and a patient-clustered percentile bootstrap from raw predictions.
- `meta`: random-effects pooling (DL, REML), HKSJ intervals, prediction intervals, a one-covariate
  meta-regression (e.g. gap on log dataset size) and a two-group subgroup test.
- `plan`: external test size for a target interval half-width or power, given the internal test.
- `simulate`: simulated literatures with no shift (or a given shift): K configurations compared on
  the internal test set (Gaussian-copula correlated errors), a publication threshold, dataset sizes
  matched to the review's median and IQR; exact optimism for independent configurations.
- Real multi-centre demonstration on the UCI Heart Disease data (four centres, CC BY 4.0).
- CLI: `extgap gap | auroc | meta | plan | simulate`.

## Data and licences
- UCI Heart Disease (Janosi, Steinbrunn, Pfisterer, Detrano; doi:10.24432/C52P4X), CC BY 4.0,
  downloaded by `scripts/download_heart.py`, never redistributed.
- No dental images. A public two-hospital dental panoramic set (PanoraDent, Mendeley Data
  doi:10.17632/2w8ppb94s4, CC BY 4.0) was the intended image demonstration, but its host serves a
  browser check to scripted downloads, so it is not used in v1.0.0.
- The review is used only for its published summary numbers; no data from the included studies.

## Experiments (pre-specified before running)
- E1 no-shift grid: K in {1, 5, 20}, rho in {0.5, 0.8, 0.95}, publication threshold none/0.85/0.90;
  4,000 studies each; median and mean gaps for small (<200) and large (>1000) datasets.
- E2 contrasts: constant true shift 0.04; size-dependent shift 0.6/sqrt(N); shift 0.04 plus K=20,
  rho=0.8, threshold 0.85. Exact optimism table for independent configurations.
- E3 Cleveland training, 91-patient stratified internal hold-out, external Hungary, VA, Switzerland;
  logistic regression and random forest; AUROC/accuracy gaps with bootstrap CIs; calibration-in-the-large.
- E4 all train/test centre pairs (training centres Cleveland, Hungary, VA; 50 splits) and pooled
  logit-AUROC gap (illustrative; pairs are not independent).
- E5 gap vs training size at Cleveland (30-212 patients, 200 splits).
- E6 test-set selection among 20 configurations (10 logistic penalties, 10 random forests) with
  internal test sizes 30 and 91 (100 splits).

## Acceptance criteria
Tests reproduce published reference values (Newcombe 1998 example, Wilson interval, Hanley-McNeil
SE) and statsmodels DL results; CI green on Python 3.10-3.12; every number in the README and the
technical note comes from `results/*.json`.

## Repo
Name `extgap`; description "Estimate, pool and plan internal-to-external performance gaps of
clinical AI models, with no-shift selection simulations"; topics external-validation, dental-ai,
oral-health, meta-analysis, generalization, medical-ai, sample-size, python.
Research and education use only; not a medical device.
