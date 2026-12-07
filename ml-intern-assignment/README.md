# Session risk scoring

This project trains a CatBoost classifier and replays `stream_sessions.csv` as a
row-at-a-time stream. It writes one risk score per valid session and records
malformed rows separately so they do not stop the replay.

## How to run

**Runtime and prerequisites.** The project was built and tested with Python
3.13. Install Python 3.13 and, if using the Make targets, GNU Make; internet
access is needed for the pinned Python packages. 

**Commands from a fresh checkout.** From the repository root, enter the
`ml-intern-assignment` project directory, create and activate a virtual
environment, install dependencies, run tests, and replay the stream. The
checked-in `risk_model.cbm` is ready to use, so training is optional. `make install` installs
the dependencies from `requirements.txt` into the active Python environment.

```sh
cd ml-intern-assignment
python3.13 -m venv .venv
. .venv/bin/activate
make install
make train
make test
make stream
```

On Windows PowerShell, use:

```powershell
cd .\ml-intern-assignment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
make install
make train
make test
make stream
```


**Expected result and manual setup.** The test command reports four passing
tests. Training prints holdout metrics and saves `risk_model.cbm`. Streaming
prints a completion summary and creates `scored_sessions.csv` with
`session_id,risk_score`, plus `rejected_sessions.csv` with line numbers and
reasons. With the provided stream, expect 4,422 scored rows and 8 rejected
rows. Python, Make, and internet access for package installation are
the only prerequisites; no external service needs manual startup.

## The model

**Feature preparation.** `model.ipynb` is the source of training and serving
features. The transform derives hour, weekday, month, and day from
`event_ts`(year, minute and second are excluded by the author assumes it overcomplicates the model); parses sensor JSON into per-sensor presence and mean/variance/count
features plus aggregate summaries; converts each known permission into a
binary feature; and extracts the app version from `client_ua`. Existing
numeric values stay numeric, categorical platform/build/connection values are
preserved, and missing numeric values become NaN. Session IDs, account IDs,
and labels are excluded from model inputs to avoid relying on identifiers.

**Evaluation.** Training uses a fixed random seed and a stratified 25% holdout,
then refits the serving model on all labelled rows. The holdout produced
ROC-AUC 0.987, average precision 0.937, and recall 0.882 at a 0.5 threshold.
ROC-AUC measures ranking across thresholds, while average precision and recall focuses
on the minority suspicious class (about 4.2%). Accuracy alone would hide
missed positives in this imbalanced dataset.

If I have to choose between precision and recall in this situation, I would prioritize recall. 
Because if precision is lower, it means I found more normal sessions that the model consider 
suspicious, which is fine in my opinion since the predicted suspicious sessions will be 
double-checked by human (an assumption of mine to be fair) and corrected. Whereas lower 
recall means I missed potentially suspicious sessions and there isn't anyone to double-check 
since no one knows what to look for.

**Expected performance and uncertainty.** These metrics suggest useful ranking
performance on data resembling the training split, but they are not a promise
for future sessions. The least certain part is generalization to genuinely new
accounts and real-world data: the evaluation is a random row split over
synthetic data, not a time-based or account-held-out test, and synthetic
patterns may be easier to learn than production behavior. I would expect
performance to be lower under distribution shift and would validate on
labelled, account-disjoint production samples before setting an alert policy.

## The pipeline

**Architecture.** This is a simple, local file-backed stream.
`stream_pipeline.py` reads `stream_sessions.csv` one record at a time,
`notebook_runtime.py` loads the marked feature cell from `model.ipynb`, and
CatBoost scores the transformed row. Valid results are flushed to the scored
CSV; malformed records go to the rejected CSV.

```text
stream_sessions.csv -> CSV reader -> notebook feature transform -> CatBoost
                                      |                            |
                                      +-> rejected_sessions.csv    +-> scored_sessions.csv
```

**Design and trade-offs.** A local Python file is easy to run and inspect,
needs no service setup and holds little data in memory. I
trade throughput, parallelism, durability, and continuous live input for
that simplicity as I am short on time. At 100x volume (and a longer deadline), I would use specialized tools like Spark and Kafka rather than this one-shot CSV replay.

**Model artifact flow.** The checked-in `risk_model.cbm` lets the stream run
without retraining. `make train` executes the marked imports, feature, and
training cells in `model.ipynb`; training evaluates a holdout, fits on all
labelled sessions, and writes the artifact at the project root. The stream
loads that file once at startup and uses the same notebook-defined feature
transform, keeping training and inference schemas aligned. Regenerate the
artifact whenever the model or feature definition changes.

**Failure handling and lag.** A malformed timestamp, JSON payload, or numeric
value is written to `rejected_sessions.csv` with its line number and reason;
the next row is still processed. A missing or unreadable model fails startup
with a nonzero error rather than emitting fake scores. Since there is no queue,
a slow consumer does not build an in-memory backlog: replay simply takes
longer. The trade-off is that replay stops at end-of-file; restarting begins
again and recreates the output files, so it is not a resumable live consumer.

**Production work remaining.** Before production use, I would first use a proper specialized tool (Spark, Kafka...), then try to do at least some of these:

- Add logs and metrics for failures, rejected rows, and processing delay.
- Use a durable queue with checkpoints and a dead-letter queue so processing
  can resume safely.
- Version models and features, and monitor score quality for data drift.
