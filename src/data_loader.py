
from pathlib import Path
import zipfile
import pandas as pd

EXPECTED = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]


def resolve_split(raw_dir, split):
    raw = Path(raw_dir)

    candidates = {
        "train": [
            "release_train_patients.csv",
            "release_train_patients.zip",
            "train.csv"
        ],
        "validate": [
            "release_validate_patients.csv",
            "release_validate_patients.zip",
            "validate.csv"
        ],
        "test": [
            "release_test_patients.csv",
            "release_test_patients.zip",
            "test.csv"
        ],
    }[split]

    for name in candidates:
        p = raw / name
        if p.exists():
            return p

    raise FileNotFoundError(
        f"Missing {split} split in {raw}. "
        "Run: python -m src.data_download"
    )


def read_split(raw_dir, split, nrows=None):
    path = resolve_split(raw_dir, split)

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [
                n for n in zf.namelist()
                if not n.endswith("/")
            ]

            if not members:
                raise ValueError(
                    f"No data file found inside {path}"
                )

            csv_file = next(
                (
                    n for n in members
                    if n.lower().endswith(".csv")
                ),
                members[0]
            )

            with zf.open(csv_file) as f:
                df = pd.read_csv(f, nrows=nrows)

    else:
        df = pd.read_csv(path, nrows=nrows)

    missing = set(EXPECTED) - set(df.columns)

    if missing:
        raise ValueError(
            f"{split} data missing columns: {sorted(missing)}"
        )

    return df


def load_metadata(raw_dir):
    import json

    raw = Path(raw_dir)

    with (raw / "release_evidences.json").open(
        encoding="utf-8"
    ) as f:
        evidences = json.load(f)

    with (raw / "release_conditions.json").open(
        encoding="utf-8"
    ) as f:
        conditions = json.load(f)

    return evidences, conditions

