# Validation — 13 December 2026

Executed on Python 3.12.16, Linux. Main packages: scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, Streamlit 1.68.0, pytest 9.2.0; the exact environment is in requirements-tested.txt.

- `python evaluate.py`: fitted an actual constrained classifier and exported 1,200 synthetic training observations, 400 separate-card test outcomes, predictions, an example curve and full-precision metrics.
- `python -m pytest -q`: **14 passed**, one physical-core detection warning, in 2.91 seconds.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q model.py app.py evaluate.py tests`: succeeded.
- Started Streamlit on loopback port 8543, requested `/_stcore/health`, received HTTP 200 and `ok`, then terminated the server.

The warning came from joblib's container physical-core detection; it fell back to logical cores and did not prevent completion. Native fitting/prediction thread pools are limited to two in code. No claim of warning-free execution is made.

Tests cover card/observation ID separation, four rows per card, deterministic generation, exact train-only fit inputs and labels, no fit calls during curve/evaluation, all three monotone directions and bounds, hand-worked threshold edge cases, curve-order rejection, metric recomputation, model repeatability, ID independence, fixed iteration count, invalid numeric schemas/alignment/labels, and actual Streamlit slider and title reruns.

Measured Brier 0.15913029928457362, log loss 0.49149601675682647 and accuracy 0.76. Baseline Brier 0.24809236111111105, log loss 0.6893277714687565 and accuracy 0.545. These reflect invented outcomes from 100 held-out fictional cards, not real memory quality.

AppTest exercises executable UI behavior; the health check separately confirms startup. No manual browser audit, hosted deployment, real-person evaluation, calibration study or effectiveness intervention was performed.
