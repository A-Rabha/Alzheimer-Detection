from pathlib import Path

import pandas as pd

from modules.config import (
    DT_RESULTS_CSV,
    ML_REGRESSION_DIR,
    STATISTICAL_REGRESSION_DIR,
    SVC_RESULTS_CSV,
)


RESULT_COLUMNS = [
    "feat_set",
    "dct_num",
    "num_R_form",
    "model",
    "test_Accuracy",
    "test_Precision",
    "test_Recall",
    "test_F1-score",
    "test_TN",
    "test_FP",
    "test_FN",
    "test_TP",
]
METRIC_COLUMNS = [
    "test_Accuracy",
    "test_Precision",
    "test_Recall",
    "test_F1-score",
]
REGRESSION_METRIC_COLUMNS = [
    "test_rmse",
    "test_mae",
    "test_r2",
    "test_pearson",
]


def load_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Saved results CSV was not found: {path}")

    results = pd.read_csv(path)
    missing = [column for column in RESULT_COLUMNS if column not in results.columns]
    if missing:
        raise ValueError(
            f"Results file {path.name} is missing required columns: "
            + ", ".join(missing)
        )
    if results.empty:
        raise ValueError(f"Saved results CSV has no configuration rows: {path}")

    for column in METRIC_COLUMNS + [
        "dct_num",
        "num_R_form",
        "test_TN",
        "test_FP",
        "test_FN",
        "test_TP",
    ]:
        results[column] = pd.to_numeric(results[column], errors="coerce")
    results["feat_set"] = results["feat_set"].astype(str)
    results["model"] = results["model"].astype(str)
    return results


def load_classifier_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_results(DT_RESULTS_CSV), load_results(SVC_RESULTS_CSV)


def best_configuration(results: pd.DataFrame) -> pd.Series:
    usable = results.dropna(subset=["test_Accuracy"])
    if usable.empty:
        raise ValueError("No numeric test-accuracy values are available.")
    return usable.loc[usable["test_Accuracy"].idxmax()]


def confusion_matrix_from_row(row: pd.Series) -> list[list[int]]:
    values = ["test_TN", "test_FP", "test_FN", "test_TP"]
    if any(pd.isna(row.get(column)) for column in values):
        raise ValueError("This result row does not contain a complete confusion matrix.")
    return [
        [int(row["test_TN"]), int(row["test_FP"])],
        [int(row["test_FN"]), int(row["test_TP"])],
    ]


def load_regression_results() -> dict[str, pd.DataFrame]:
    paths = {
        "ML · SVR": ML_REGRESSION_DIR / "regression_svr_combined_results.csv",
        "ML · Decision Tree": ML_REGRESSION_DIR / "regression_dt_combined_results.csv",
        "Statistical · SVR": (
            STATISTICAL_REGRESSION_DIR / "regression_svr_combined_results.csv"
        ),
        "Statistical · Decision Tree": (
            STATISTICAL_REGRESSION_DIR / "regression_dt_combined_results.csv"
        ),
    }
    results = {}
    required = [
        "feat_set",
        "dct_num",
        "num_R_form",
        "model",
        *REGRESSION_METRIC_COLUMNS,
    ]
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Saved regression results were not found: {path}")
        frame = pd.read_csv(path)
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(
                f"Regression results file {path.name} is missing: "
                + ", ".join(missing)
            )
        if frame.empty:
            raise ValueError(f"Saved regression results CSV has no rows: {path}")
        for column in [
            "dct_num",
            "num_R_form",
            *REGRESSION_METRIC_COLUMNS,
        ]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        results[label] = frame
    return results


def best_regression_configuration(results: pd.DataFrame) -> pd.Series:
    usable = results.dropna(subset=["test_mae"])
    if usable.empty:
        raise ValueError("No numeric test MAE values are available.")
    return usable.loc[usable["test_mae"].idxmin()]
