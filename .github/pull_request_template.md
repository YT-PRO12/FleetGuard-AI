## Change summary
<!-- Describe the dataset, preprocessing, model, evaluation, or Streamlit behavior changed. -->

## ML validity
- [ ] Predictor columns exclude identifiers and target-derived failure labels.
- [ ] Train/test separation and stratification are preserved.
- [ ] Scaling/encoding are fitted within the training pipeline only.
- [ ] Class imbalance is addressed without contaminating evaluation.
- [ ] Per-class precision, recall, F1, and confusion-matrix context are reviewed.
- [ ] The selected metric reflects the failure-class objective, not accuracy alone.

## Dataset and claims
- [ ] AI4I 2020 is described as a synthetic industrial benchmark, not vehicle telemetry.
- [ ] Model results match the checked-in evaluation artifact.
- [ ] No real industrial/customer telemetry or secrets are committed.

## Verification
```text
<!-- Include exact training, test, and app commands with dataset/model version. -->
```
- [ ] Tests cover preprocessing and prediction edge cases.
- [ ] Saved model and application use the same feature contract.

## Reviewer notes
<!-- Record model limitations, threshold implications, and retraining impact. -->