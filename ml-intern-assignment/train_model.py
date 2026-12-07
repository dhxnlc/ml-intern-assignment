import argparse
import csv
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from feature_engineering import CATEGORICAL_FEATURES, FEATURE_COLUMNS, transform_session


BASE_DIR = Path(__file__).resolve().parent


def load_training_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a label column")
        rows = list(reader)

    features = []
    labels = []
    for line_number, row in enumerate(rows, start=2):
        try:
            features.append(transform_session(row))
            labels.append(int(row["label"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid training row at line {line_number}: {exc}") from exc

    X = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    y = pd.Series(labels, name="label")
    return X, y


def new_model() -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=150,
        learning_rate=0.08,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )


def train(training_csv: Path, model_path: Path) -> None:
    X, y = load_training_data(training_csv)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    evaluation_model = new_model()
    evaluation_model.fit(
        X_train,
        y_train,
        cat_features=list(CATEGORICAL_FEATURES),
    )
    risk_scores = evaluation_model.predict_proba(X_valid)[:, 1]
    print(f"Holdout ROC-AUC: {roc_auc_score(y_valid, risk_scores):.3f}")
    print(f"Holdout average precision: {average_precision_score(y_valid, risk_scores):.3f}")

    final_model = new_model()
    final_model.fit(X, y, cat_features=list(CATEGORICAL_FEATURES))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(model_path))
    print(f"Saved model: {model_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the session risk model.")
    parser.add_argument("--training-csv", type=Path, default=BASE_DIR / "sessions_train.csv")
    parser.add_argument("--model", type=Path, default=BASE_DIR / "risk_model.cbm")
    args = parser.parse_args()
    train(args.training_csv, args.model)


if __name__ == "__main__":
    main()
