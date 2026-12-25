extgap v1.0.0 - first public release.

Estimate, pool and plan internal-to-external performance gaps of clinical AI models, and see how much gap appears with no distribution shift.

- `gaps`: absolute gap, relative drop and logit gap with intervals (proportions, AUROC, per-case means, patient-clustered bootstrap)
- `meta`: random-effects pooling (DL, REML), HKSJ and prediction intervals, meta-regression, subgroup test
- `plan`: external test size for a target interval half-width or power
- `simulate`: simulated literatures with test-set model selection and publication selection; dataset sizes matched to Zhu et al. (BMC Med Inform Decis Mak 2026, doi:10.1186/s12911-026-03627-6)
- CLI: `extgap gap | auroc | meta | plan | simulate`
- Experiments: no-shift simulation grid; four-centre UCI Heart Disease demonstration (CC BY 4.0, downloaded by script)
- 29 tests; technical note attached (docs/technical_note.pdf)

Research and education use only; not a medical device.
