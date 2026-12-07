# Session risk scoring

This project trains a CatBoost classifier and replays `stream_sessions.csv` one
session at a time through a file-backed scoring pipeline. The stream consumer
loads the saved model once, writes `session_id` and `risk_score` to
`scored_sessions.csv`, and sends invalid input rows to `rejected_sessions.csv`.

## How to run

Requirements: Python 3.13 and GNU Make. No broker or external service is needed.
From a fresh checkout:

```sh
cd ml-intern-assignment
python3.13 -m venv .venv
. .venv/bin/activate
make install
make test
make train
make stream
```

On Windows PowerShell, create and activate the environment with:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
make install
make test
make train
make stream
```

Training evaluates a stratified holdout split, then fits the
deployable model on all labelled sessions and saves `risk_model.cbm`. The
stream command replays the input once with a 10 ms pause between rows. It
finishes with a scored count and rejected count; the output CSVs are recreated
on each run. Set `--interval 0` for immediate replay:

```sh
python stream_pipeline.py --interval 0
```

## Model and features

The notebook is the single source of model training and feature transforms.
`notebook_runtime.py` executes its marked cells for Make targets, while the
stream consumer loads the marked feature cell directly from `model.ipynb`;
no Jupyter server is needed to run the pipeline. The unit tests only exercise
standard-library feature parsing; training and scoring require the pinned
packages installed above.
The transforms derive hour, weekday, month, and day from `event_ts`; flatten known
sensor readings and compute sensor summaries from `sensor_payload`; create a
binary column for every known permission; and extract the client app version
from `client_ua`. Numeric fields remain numeric (with missing values
represented as NaN); platform/build/connection and app version are categorical
features. Identifiers and labels are excluded from model features.

The model is CatBoost with a fixed seed and a stratified 25% holdout. Training
measured ROC-AUC 0.987 and average precision 0.937 on that holdout. These
metrics are more informative than accuracy for the roughly 4% positive class.
The model is then retrained on all labelled sessions for serving. The holdout
is a single split, so I would expect useful ranking performance but would not
assume those exact numbers on new data; the synthetic data and distribution
shift to genuinely new accounts are the least certain parts.

## Pipeline design and failure behavior

```text
stream_sessions.csv -> CSV row reader -> feature transform -> CatBoost
                                                    |            |
                                                    |            +-> scored_sessions.csv
                                                    +--------------> rejected_sessions.csv
```

This synchronous file replay is intentionally small: it needs no broker or
service setup, and reading/processing one row at a time provides natural
backpressure. Each valid row is flushed to the scored CSV immediately. A row
with missing/invalid required data (including malformed JSON, timestamps, or
numeric values) is recorded with its line number and reason in the rejected
CSV, after which replay continues. Model load failures and scoring/programming
errors are not silently treated as bad records; they stop the process
explicitly. A production deployment at much higher volume would use a durable
broker, partitioned consumers, monitoring/alerts, and idempotent output
storage.
