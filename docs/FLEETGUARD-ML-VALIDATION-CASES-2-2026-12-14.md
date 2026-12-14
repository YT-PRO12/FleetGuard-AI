# FleetGuard ML validation cases

- Keep identifier and failure-mode columns out of model predictors.
- Use stratified splits for imbalanced failure labels.
- Fit preprocessing only on training data to prevent leakage.
- Report minority-class precision, recall, and F1 alongside accuracy.
- Persist preprocessing and estimator as one reproducible pipeline.

Review note: these are regression expectations. They are not a claim that the checks have been executed.
