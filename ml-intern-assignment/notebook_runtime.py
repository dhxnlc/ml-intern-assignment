import argparse
import json
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
IMPORTS_CELL_MARKER = "# @risk-imports"
FEATURE_CELL_MARKER = "# @risk-features"
TRAINING_CELL_MARKER = "# @risk-training"


def _execute_cells(notebook_path: Path, markers: set[str]) -> dict[str, Any]:
    with notebook_path.open("r", encoding="utf-8") as source:
        notebook = json.load(source)

    namespace: dict[str, Any] = {"__name__": "__notebook__"}
    executed = 0
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        code = cell.get("source", [])
        code = code if isinstance(code, str) else "".join(code)
        first_line = code.splitlines()[0].strip() if code.splitlines() else ""
        if first_line not in markers:
            continue
        try:
            exec(compile(code, f"{notebook_path} [{cell.get('id', 'unknown')}]", "exec"), namespace)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to execute tagged code cell {cell.get('id', 'unknown')} "
                f"in {notebook_path}"
            ) from exc
        executed += 1
    if executed == 0:
        raise ValueError(f"No notebook cells found for markers: {sorted(markers)}")
    return namespace


def load_feature_namespace(notebook_path: Path) -> dict[str, Any]:
    return _execute_cells(notebook_path, {FEATURE_CELL_MARKER})


def train_from_notebook(notebook_path: Path) -> None:
    _execute_cells(
        notebook_path,
        {IMPORTS_CELL_MARKER, FEATURE_CELL_MARKER, TRAINING_CELL_MARKER},
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute the tagged training cells from model.ipynb."
    )
    parser.add_argument("command", choices=("train",))
    parser.add_argument("--notebook", type=Path, default=BASE_DIR / "model.ipynb")
    args = parser.parse_args()

    if args.command == "train":
        train_from_notebook(args.notebook)


if __name__ == "__main__":
    main()
