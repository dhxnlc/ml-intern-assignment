import argparse
import csv
import time
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from notebook_runtime import load_feature_namespace


BASE_DIR = Path(__file__).resolve().parent


def score_stream(
    input_path: Path,
    model_path: Path,
    notebook_path: Path,
    output_path: Path,
    dead_letter_path: Path,
    interval: float,
) -> tuple[int, int]:
    feature_namespace = load_feature_namespace(notebook_path)
    feature_columns = feature_namespace["FEATURE_COLUMNS"]
    invalid_record = feature_namespace["InvalidRecord"]
    transform_session = feature_namespace["transform_session"]

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
    scored_count = 0
    rejected_count = 0

    with (
        input_path.open("r", encoding="utf-8-sig", newline="") as source,
        output_path.open("w", encoding="utf-8", newline="") as scored_file,
        dead_letter_path.open("w", encoding="utf-8", newline="") as rejected_file,
    ):
        reader = csv.DictReader(source)
        required_columns = {"session_id", "event_ts", "sensor_payload"}
        missing_columns = required_columns.difference(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"Input is missing required columns: {sorted(missing_columns)}")

        scored_writer = csv.DictWriter(
            scored_file, fieldnames=("session_id", "risk_score")
        )
        rejected_writer = csv.DictWriter(
            rejected_file, fieldnames=("line_number", "session_id", "reason")
        )
        scored_writer.writeheader()
        rejected_writer.writeheader()

        for line_number, row in enumerate(reader, start=2):
            session_id = row.get("session_id") or ""
            try:
                if None in row:
                    raise invalid_record("CSV row has more fields than the header")
                features = transform_session(row)
            except invalid_record as exc:
                rejected_writer.writerow(
                    {
                        "line_number": line_number,
                        "session_id": session_id,
                        "reason": str(exc),
                    }
                )
                rejected_file.flush()
                rejected_count += 1
            else:
                model_input = pd.DataFrame([features], columns=feature_columns)
                risk_score = float(model.predict_proba(model_input)[0, 1])
                scored_writer.writerow(
                    {"session_id": session_id, "risk_score": f"{risk_score:.8f}"}
                )
                scored_file.flush()
                scored_count += 1

            if interval:
                time.sleep(interval)

    print(f"Replay complete: {scored_count} scored, {rejected_count} rejected.")
    print(f"Scored output: {output_path}")
    print(f"Rejected records: {dead_letter_path}")
    return scored_count, rejected_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a session CSV as a stream and score each valid session."
    )
    parser.add_argument("--input", type=Path, default=BASE_DIR / "stream_sessions.csv")
    parser.add_argument("--model", type=Path, default=BASE_DIR / "risk_model.cbm")
    parser.add_argument("--notebook", type=Path, default=BASE_DIR / "model.ipynb")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "scored_sessions.csv")
    parser.add_argument(
        "--dead-letter", type=Path, default=BASE_DIR / "rejected_sessions.csv"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.01,
        help="Seconds between input records; set to 0 for fastest replay.",
    )
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval must be non-negative")
    score_stream(
        args.input,
        args.model,
        args.notebook,
        args.output,
        args.dead_letter,
        args.interval,
    )


if __name__ == "__main__":
    main()
