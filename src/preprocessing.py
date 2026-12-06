"""Shared data loading, validation, splitting, and preprocessing.

Both experiments use the Portuguese course table and the same students.
Experiment A predicts G3 without G1 and G2.
Experiment B predicts G3 with G1 and G2 included.

The saved files in results/splits/ are the split every teammate should use.
Do not create a new train-test split or a new set of cross-validation folds.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_POR_PATH = REPO_ROOT / "data" / "raw" / "student-por.csv"
RAW_MAT_PATH = REPO_ROOT / "data" / "raw" / "student-mat.csv"
CLEAN_PATH = REPO_ROOT / "data" / "processed" / "student_por_clean.csv"
SPLITS_DIR = REPO_ROOT / "results" / "splits"

TARGET = "G3"
PREVIOUS_GRADES = ["G1", "G2"]

# Column order matches the raw Portuguese file.
ALL_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    "absences", "G1", "G2", "G3",
]

# String columns. OneHotEncoder learns their levels from training rows only.
CATEGORICAL_FEATURES = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic",
]

# Integers, including ordered survey scales. Those scales are kept as numbers.
# This treats the gaps between adjacent codes as equal. See DATA_DICTIONARY.md.
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

ALLOWED_CATEGORIES = {
    "school": {"GP", "MS"},
    "sex": {"F", "M"},
    "address": {"U", "R"},
    "famsize": {"LE3", "GT3"},
    "Pstatus": {"T", "A"},
    "Mjob": {"teacher", "health", "services", "at_home", "other"},
    "Fjob": {"teacher", "health", "services", "at_home", "other"},
    "reason": {"home", "reputation", "course", "other"},
    "guardian": {"mother", "father", "other"},
    "schoolsup": {"yes", "no"},
    "famsup": {"yes", "no"},
    "paid": {"yes", "no"},
    "activities": {"yes", "no"},
    "nursery": {"yes", "no"},
    "higher": {"yes", "no"},
    "internet": {"yes", "no"},
    "romantic": {"yes", "no"},
}

# Inclusive ranges from student.txt. Zero is inside the documented grade range.
# failures can be 0 in the file. The codebook's "else 4" wording allows 4,
# and 0, 1, 2, and 3 are smaller counts, so 0 through 4 are accepted.
ALLOWED_RANGES = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20),
}

MERGE_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "nursery", "internet",
]


def load_raw_course(course):
    """Read one raw UCI course file. course is 'por' or 'mat'."""
    if course == "por":
        path = RAW_POR_PATH
    elif course == "mat":
        path = RAW_MAT_PATH
    else:
        raise ValueError("course must be 'por' or 'mat'")
    return pd.read_csv(path, sep=";")


def load_clean_data():
    """Read the validated Portuguese table saved by the cleaning notebook."""
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(
            "Cleaned data was not found. Run notebooks/01_data_cleaning.ipynb first."
        )
    data = pd.read_csv(CLEAN_PATH)
    missing = [column for column in ALL_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Cleaned data is missing columns: {missing}")
    return data.loc[:, ALL_COLUMNS].copy()


def save_clean_data(data):
    """Write the Portuguese table without changing row order."""
    report = validation_report(data)
    failures = report.loc[report["result"] == "Fail"]
    if not failures.empty:
        names = ", ".join(failures["check"].tolist())
        raise ValueError(f"Cleaned data failed validation: {names}")
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.loc[:, ALL_COLUMNS].to_csv(CLEAN_PATH, index=False)
    return CLEAN_PATH


def validation_report(data):
    """Check the Portuguese table against the codebook. Returns one row per check."""
    rows = []

    def add(check, passed, detail):
        rows.append({
            "check": check,
            "result": "Pass" if passed else "Fail",
            "detail": detail,
        })

    add(
        "row_count",
        len(data) == 649,
        f"{len(data)} rows (expected 649 Portuguese students)",
    )
    add(
        "columns",
        list(data.columns) == ALL_COLUMNS,
        f"{data.shape[1]} columns",
    )
    missing_cells = int(data.isna().sum().sum()) if set(ALL_COLUMNS).issubset(data.columns) else -1
    add("missing_values", missing_cells == 0, f"{missing_cells} missing cells")

    if set(ALL_COLUMNS).issubset(data.columns):
        duplicate_rows = int(data.duplicated().sum())
        add("duplicate_rows", duplicate_rows == 0, f"{duplicate_rows} fully duplicated rows")

        for column, allowed in ALLOWED_CATEGORIES.items():
            observed = set(data[column].astype(str))
            unknown = sorted(observed - allowed)
            whitespace = int((data[column].astype(str) != data[column].astype(str).str.strip()).sum())
            add(
                f"categories_{column}",
                not unknown and whitespace == 0,
                f"observed {sorted(observed)}; outside codebook {unknown or 'none'}",
            )

        for column, (low, high) in ALLOWED_RANGES.items():
            numeric = pd.to_numeric(data[column], errors="coerce")
            outside = int((~numeric.between(low, high)).sum())
            non_numeric = int(numeric.isna().sum())
            add(
                f"range_{column}",
                outside == 0 and non_numeric == 0,
                (
                    f"min {numeric.min()}, max {numeric.max()}, "
                    f"outside {low}–{high}: {outside}, non-numeric: {non_numeric}"
                ),
            )

    return pd.DataFrame(rows)


def feature_columns(experiment):
    """Columns used as predictors. G3 is never included."""
    experiment = _check_experiment(experiment)
    excluded = {TARGET}
    if experiment == "A":
        excluded.update(PREVIOUS_GRADES)
    return [column for column in ALL_COLUMNS if column not in excluded]


def get_xy(data, experiment, row_indices):
    """Return X and y for the requested experiment and row positions.

    row_indices are positions in the cleaned table, not student IDs.
    """
    columns = feature_columns(experiment)
    subset = data.iloc[np.asarray(row_indices)]
    X = subset.loc[:, columns].copy()
    y = subset.loc[:, TARGET].copy()
    y.name = TARGET
    return X, y


def build_preprocessor(experiment):
    """Return an unfitted transformer for Experiment A or B.

    Fit it on training rows only. Inside cross-validation, fit it on that
    fold's training rows, not on the validation rows and not on the test set.
    Unknown category levels become zeros because handle_unknown='ignore'.
    """
    experiment = _check_experiment(experiment)
    numeric_features = list(NUMERIC_FEATURES)
    if experiment == "B":
        numeric_features = numeric_features + PREVIOUS_GRADES

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            ("categorical", encoder, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def regression_metrics(y_true, y_pred):
    """MAE and RMSE in final-grade points."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
    }


def create_splits(n_rows):
    """Build the shared 80/20 split and the five folds of the training rows."""
    row_indices = np.arange(n_rows)
    train_idx, test_idx = train_test_split(
        row_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    folder = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cv_folds = []
    for train_positions, val_positions in folder.split(train_idx):
        cv_folds.append({
            "train_idx": train_idx[train_positions],
            "val_idx": train_idx[val_positions],
        })

    splits = {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "cv_folds": cv_folds,
    }
    check_splits(n_rows, splits)
    return splits


def create_and_save_splits(n_rows):
    """Create the shared split and write it under results/splits/."""
    splits = create_splits(n_rows)
    save_splits(splits)
    return splits


def save_splits(splits):
    """Write train indices, test indices, and all five cross-validation folds."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_index": splits["train_idx"]}).to_csv(
        SPLITS_DIR / "train_idx.csv", index=False
    )
    pd.DataFrame({"row_index": splits["test_idx"]}).to_csv(
        SPLITS_DIR / "test_idx.csv", index=False
    )

    fold_rows = []
    for fold_id, fold in enumerate(splits["cv_folds"]):
        for row_index in fold["train_idx"]:
            fold_rows.append({
                "fold": fold_id,
                "role": "train",
                "row_index": int(row_index),
            })
        for row_index in fold["val_idx"]:
            fold_rows.append({
                "fold": fold_id,
                "role": "val",
                "row_index": int(row_index),
            })
    pd.DataFrame(fold_rows).to_csv(SPLITS_DIR / "cv_folds.csv", index=False)


def load_splits():
    """Read the saved split. Raises an error if the files are missing or inconsistent."""
    required = ["train_idx.csv", "test_idx.csv", "cv_folds.csv"]
    missing = [name for name in required if not (SPLITS_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Saved splits were not found. Run notebooks/01_data_cleaning.ipynb first."
        )

    train_idx = pd.read_csv(SPLITS_DIR / "train_idx.csv")["row_index"].to_numpy()
    test_idx = pd.read_csv(SPLITS_DIR / "test_idx.csv")["row_index"].to_numpy()
    folds = pd.read_csv(SPLITS_DIR / "cv_folds.csv")

    cv_folds = []
    for fold_id in range(N_SPLITS):
        fold = folds.loc[folds["fold"] == fold_id]
        cv_folds.append({
            "train_idx": fold.loc[fold["role"] == "train", "row_index"].to_numpy(),
            "val_idx": fold.loc[fold["role"] == "val", "row_index"].to_numpy(),
        })

    splits = {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "cv_folds": cv_folds,
    }
    check_splits(len(train_idx) + len(test_idx), splits)
    return splits


def check_splits(n_rows, splits):
    """Confirm that the test set is held out and that every training row has one validation fold."""
    train_idx = np.asarray(splits["train_idx"])
    test_idx = np.asarray(splits["test_idx"])
    if len(train_idx) + len(test_idx) != n_rows:
        raise ValueError("Train and test indices do not cover the table once.")
    if len(np.intersect1d(train_idx, test_idx)) != 0:
        raise ValueError("A row appears in both the training and test sets.")
    if set(train_idx).union(test_idx) != set(range(n_rows)):
        raise ValueError("Train and test indices are not exactly the row positions 0..n-1.")
    if len(splits["cv_folds"]) != N_SPLITS:
        raise ValueError(f"Expected {N_SPLITS} cross-validation folds.")

    train_set = set(train_idx.tolist())
    validation_counts = {int(index): 0 for index in train_idx}
    for fold in splits["cv_folds"]:
        fold_train = set(np.asarray(fold["train_idx"]).tolist())
        fold_val = set(np.asarray(fold["val_idx"]).tolist())
        if fold_train.intersection(fold_val):
            raise ValueError("A cross-validation fold has a row in both train and validation.")
        if fold_train.union(fold_val) != train_set:
            raise ValueError("A cross-validation fold does not match the training set.")
        if fold_val.intersection(set(test_idx.tolist())):
            raise ValueError("A test row entered a cross-validation fold.")
        for index in fold_val:
            validation_counts[int(index)] += 1

    if any(count != 1 for count in validation_counts.values()):
        raise ValueError("Each training row must be the validation row in exactly one fold.")


def split_summary(splits):
    """Return the size of the training set, test set, and each fold."""
    rows = [
        {"portion": "train", "fold": "", "n_rows": len(splits["train_idx"])},
        {"portion": "test", "fold": "", "n_rows": len(splits["test_idx"])},
    ]
    for fold_id, fold in enumerate(splits["cv_folds"]):
        rows.append({
            "portion": "cv_train",
            "fold": fold_id,
            "n_rows": len(fold["train_idx"]),
        })
        rows.append({
            "portion": "cv_val",
            "fold": fold_id,
            "n_rows": len(fold["val_idx"]),
        })
    return pd.DataFrame(rows)


def _check_experiment(experiment):
    experiment = str(experiment).upper()
    if experiment not in {"A", "B"}:
        raise ValueError("experiment must be 'A' or 'B'")
    return experiment
