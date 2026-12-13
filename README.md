# RecallWindow ML

An interactive **monotone ML recall-curve simulator**. Change fictional difficulty and prior practice count, inspect how the model score changes over delay, and find where a chosen score threshold is crossed on a sampled grid. Add a concept title to a simple rehearsal prompt.

This is distinct from Future Day's goal/milestone planner: RecallWindow explores a supervised binary outcome model, monotonic constraints, separate-card evaluation and threshold-window edge cases.

**All model training and evaluation data is invented. Scores are not your personal memory probabilities or a validated review schedule.** This tool does not predict the future, alter time perception, hypnotize, manipulate the brain or demonstrate improved memory. The rehearsal card is a fixed text template, not an LLM response.

Runs locally without paid services, API keys, accounts, remote inference or downloaded pretrained weights. Internet is required to install dependencies, then training and inference are local.

## Run

Tested with Python 3.12.16 on Linux. Python 3.12 is recommended; other platforms and versions were not verified.

```bash
git clone https://github.com/AdarshVasth/recallwindow-ml.git
cd recallwindow-ml
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py
```

Open the localhost URL printed by Streamlit. Change **Fictional difficulty**, **Fictional prior practice count** and **Experimental score threshold**. The curve covers 0.25–30 days in quarter-day increments. You can download the curve or test audit as CSV. The concept title affects only the displayed rehearsal text, not ML features.

```bash
python evaluate.py      # regenerate committed synthetic examples and results
python -m pytest -q    # model, mathematics, leakage, window and interface checks
python -m pip check
```

`requirements-tested.txt` records the exact tested environment; `requirements.txt` gives top-level ranges. The app trains and caches a small model in memory, uses no serialized external models and saves no entered title on the server. It binds to loopback and disables telemetry. No calendar, notification, public-chain or cloud storage integration is included.

A container may emit a joblib physical-core detection warning and fall back to logical cores. The verified run completed successfully with this warning. If needed, set `LOKY_MAX_CPU_COUNT=2` in your shell before running. The code also bounds native thread pools to two threads during fitting and prediction.

## Architecture

- `model.py`: input bounds, original card simulator, model fitting, score curves, grid-window rules and evaluation.
- `app.py`: scenario sliders, editable rehearsal title, score plot, clear edge-state messages and CSV exports.
- `evaluate.py`: deterministic benchmark export.
- `tests/`: group separation, fit-boundary audit, monotonicity, hand-worked windows, metric recomputation and executable interface tests.
- `data/`: full fictional training observations, held-out predictions, example curve and measured metrics.
- `docs/`: learning guide and validation record.

### Actual ML functionality

A `HistGradientBoostingClassifier` fits binary recalled/not-recalled outcomes with:

```
loss='log_loss', max_iter=100, learning_rate=0.07,
max_leaf_nodes=7, l2_regularization=1,
monotonic_cst=[-1, -1, 1], early_stopping=False,
random_state=41
```

Its three features, in order, are `delay_days`, `difficulty`, `practice_count`. The model learns tree splits and leaf values from the training rows. The directions are explicitly **imposed assumptions**: holding other features fixed, the positive-class score cannot increase with delay or difficulty and cannot decrease with practice count. These are not scientific laws discovered about people. No text, card IDs, hidden simulator offsets or test labels enter the fitted model.

No internal validation split or early stopping is used, so rows from a training card cannot leak into a separate early-stopping set. The model has fixed hyperparameters; there is no test-based tuning. A baseline returns the overall training recall prevalence for every test observation. Model scores use `predict_proba` but have not been calibrated.

### Window calculation

Evaluate 120 delays from 0.25 through 30 days. Select the largest sampled delay whose score is at least the chosen threshold:

- **not_reached**: even the earliest sampled delay does not meet the threshold; no day is returned.
- **crossed**: the last qualifying sample is returned; a later sample falls below threshold. The precise crossing is only bounded by the grid, not solved continuously.
- **range_limit**: the threshold is still met at 30 days; no later crossing has been evaluated.

This is a score-grid diagnostic, not an actual recommended review date or guarantee of retention. Decision-tree scores can be flat across many delays.

## Original synthetic data and protocol

Training uses **300 fictional cards × 4 observations = 1,200 rows**, seed 41. Test data comes from a separate generator call with **100 different fictional cards × 4 observations = 400 rows**, seed 10041. All card and observation IDs are disjoint across these calls. Evaluation is on new cards, not a random row split that mixes observations of the same card.

The generator draws delay uniformly from 0.25–30 days, one difficulty uniformly from 0–1 per card, practice counts uniformly as integers 0–10 per observation, and an unobserved card offset from Normal(0, 0.4). The invented logit is:

```
1.7 - 1.2 * log(1 + delay_days) - 1.8 * difficulty
    + 0.45 * practice_count + card_offset
```

The sigmoid of this value defines a Bernoulli probability, from which a binary outcome is sampled. Card difficulty and offset are shared by its four rows, so observations within a card are correlated. Practice/delay values are independently sampled scenarios, **not a longitudinal simulation of learning**, and the counter is not a measured history of successful recalls. The feature distributions, directions and coefficients are invented for teaching. No data from users or real learners is included.

### Measured separate-card results

| Method | Brier score ↓ | Log loss ↓ | Accuracy at 0.5 ↑ |
|---|---:|---:|---:|
| Monotone boosting | 0.159130 | 0.491496 | 76.0% |
| Training prevalence | 0.248092 | 0.689328 | 54.5% |

Brier score is mean squared probability error; log loss penalizes wrong, confident scores. Accuracy uses a fixed 0.5 threshold. Full-precision values are in `data/metrics.json`; predictions and card IDs are in `data/test_audit.csv`. These scores describe one synthetic benchmark with 100 test cards, not personal forecasting quality or memory benefits. No confidence intervals or calibration study were performed.

## Limits and rights

- Real recall can depend on many unmodelled factors. Inputs and simulator outcomes are not validated measurements of anyone's memory.
- Monotonicity guarantees consistency with imposed directions, not correctness, calibration or causality.
- The 0.25–30 day and 0–10 count ranges bound the toy domain; the app refuses unsupported numeric inputs. No estimate of years-long recall is made.
- Rehearsal text merely repeats the title inside a fixed prompt; it does not understand the concept or check an explanation.
- No deployment, manual cross-browser audit, real-user evaluation, hypnosis or neuroscience intervention is claimed.
- Original source and generated CSVs are MIT licensed. Dependencies retain their own licenses. No credentials, private files, real learning records or external media are published.

Read [the learning guide](docs/LEARNING_GUIDE.md) and [validation record](docs/VALIDATION.md) to prepare for explaining the project in an internship interview.

## Official APIs

Checked on **13 December 2026**:

- [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html): binary positive-class monotonic constraints, fit and predict_proba.
- [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest): executable app and explicit widget reruns.
