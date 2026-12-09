# Contributing to FleetGuard AI

FleetGuard AI is an educational predictive-maintenance experiment based on the AI4I 2020 synthetic industrial dataset. It is not a vehicle-telemetry platform or a certified industrial safety system.

## Development workflow

Use the existing Python environment and dependencies from `requirements.txt`. The documented workflow is to train with `python train_model.py`, run the Streamlit interface with `python -m streamlit run app.py`, and execute the repository tests with the configured test runner. Keep training and UI logic separate.

Use focused branches and conventional commits, for example `fix(model): validate inference feature order`, `test(training): cover stratified split reproducibility`, or `docs(metrics): explain minority-class recall`.

## ML integrity

- Do not use UDI, Product ID, or failure-mode labels as predictors when they encode identity or the target.
- Keep preprocessing inside the fitted pipeline so test data cannot influence scaling or encoding.
- Preserve stratified evaluation and account for the rare failure class.
- Report per-class precision, recall, F1, and confusion-matrix context; accuracy alone is insufficient.
- Save the preprocessing and estimator together and keep the Streamlit inference schema aligned with training.
- Regenerate metrics and plots whenever the model or feature contract changes. Do not hand-edit evaluation artifacts to make results look better.

## Data and review

Use the documented synthetic benchmark and do not add real fleet, customer, or industrial sensor data. State the random seed, data split, and library versions where they affect reproducibility. Use the PR template and include exact training/test commands, metric artifacts, and limitations. Do not claim real-world failure prediction or operational validation.