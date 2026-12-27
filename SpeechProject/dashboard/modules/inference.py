import pickle
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from modules.config import (
    DT_RESULTS_CSV,
    SELECTED_DT_MODEL,
    SELECTED_SCALER,
    TEST_FEATURES_CSV,
    TRAIN_FEATURES_CSV,
)


FEATURE_COLUMNS = tuple(
    [f"var_am_{index}" for index in range(1, 5)]
    + [f"var_fm_{index}" for index in range(1, 5)]
    + [f"dct_am_{index}" for index in range(1, 17)]
    + [f"dct_fm_{index}" for index in range(1, 17)]
)
DX_TO_CLASS_ID = {"ad": 0, "cn": 1}
CLASS_ID_TO_DX = {class_id: dx for dx, class_id in DX_TO_CLASS_ID.items()}
DX_DISPLAY_NAMES = {
    "ad": "AD-class speech pattern",
    "cn": "CN-class speech pattern",
}


class InferenceError(ValueError):
    """Raised when saved inference artifacts or feature inputs are incompatible."""


@dataclass(frozen=True)
class ModelBundle:
    model: object
    scaler: object


@dataclass(frozen=True)
class ValidationReport:
    passed: bool
    message: str
    accuracy: float | None = None
    confusion: tuple[tuple[int, int], tuple[int, int]] | None = None


def load_model_bundle() -> ModelBundle:
    missing = [
        str(path)
        for path in (SELECTED_DT_MODEL, SELECTED_SCALER)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing saved inference artifact(s): " + ", ".join(missing))

    with SELECTED_DT_MODEL.open("rb") as model_file:
        model = pickle.load(model_file)
    with SELECTED_SCALER.open("rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    return ModelBundle(model=model, scaler=scaler)


def _ordered_feature_frame(
    features: pd.Series | Mapping[str, float],
) -> pd.DataFrame:
    values = pd.Series(features, dtype="float64")
    if values.index.has_duplicates:
        raise InferenceError("Feature names must be unique.")

    missing = [column for column in FEATURE_COLUMNS if column not in values.index]
    extra = [str(column) for column in values.index if column not in FEATURE_COLUMNS]
    if missing or extra:
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if extra:
            details.append("unexpected: " + ", ".join(extra))
        raise InferenceError("Feature schema mismatch (" + "; ".join(details) + ").")

    ordered = values.reindex(FEATURE_COLUMNS)
    if not np.isfinite(ordered.to_numpy()).all():
        raise InferenceError("Features contain missing or non-finite values.")
    return pd.DataFrame([ordered.to_numpy()], columns=FEATURE_COLUMNS)


def predict_features(
    features: pd.Series | Mapping[str, float],
    bundle: ModelBundle | None = None,
) -> dict[str, str | int]:
    model_bundle = bundle or load_model_bundle()
    feature_frame = _ordered_feature_frame(features)
    scaled = pd.DataFrame(
        model_bundle.scaler.transform(feature_frame),
        columns=FEATURE_COLUMNS,
    )
    predicted_id = int(model_bundle.model.predict(scaled)[0])
    if predicted_id not in CLASS_ID_TO_DX:
        raise InferenceError(f"Saved classifier returned unknown class ID {predicted_id}.")

    dx = CLASS_ID_TO_DX[predicted_id]
    return {
        "class_id": predicted_id,
        "dx": dx,
        "display_label": DX_DISPLAY_NAMES[dx],
    }


def _encode_dx(values: pd.Series) -> np.ndarray:
    encoded = values.astype(str).map(DX_TO_CLASS_ID)
    if encoded.isna().any():
        unknown = sorted(set(values.astype(str)) - set(DX_TO_CLASS_ID))
        raise InferenceError("Unknown dx label(s) in saved data: " + ", ".join(unknown))
    return encoded.to_numpy(dtype=np.int64)


def validate_saved_test_run(
    bundle: ModelBundle | None = None,
) -> ValidationReport:
    required_paths = (TRAIN_FEATURES_CSV, TEST_FEATURES_CSV, DT_RESULTS_CSV)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing validation input(s): " + ", ".join(missing))

    train = pd.read_csv(TRAIN_FEATURES_CSV)
    test = pd.read_csv(TEST_FEATURES_CSV)
    for name, frame in (("training", train), ("test", test)):
        actual_columns = [column for column in frame.columns if column not in {"mmse", "dx"}]
        if actual_columns != list(FEATURE_COLUMNS):
            raise InferenceError(
                f"The {name} feature CSV column order does not match the selected model contract."
            )

    model_bundle = bundle or load_model_bundle()
    actual = _encode_dx(test["dx"])
    test_features = test.loc[:, list(FEATURE_COLUMNS)]
    scaled = pd.DataFrame(
        model_bundle.scaler.transform(test_features),
        columns=FEATURE_COLUMNS,
    )
    predicted = np.asarray(model_bundle.model.predict(scaled), dtype=np.int64)
    observed_confusion = confusion_matrix(actual, predicted, labels=[0, 1])

    result_rows = pd.read_csv(DT_RESULTS_CSV)
    selected = result_rows[
        (result_rows["feat_set"] == "combined")
        & (pd.to_numeric(result_rows["dct_num"], errors="coerce") == 4)
        & (pd.to_numeric(result_rows["num_R_form"], errors="coerce") == 4)
        & (result_rows["model"] == "DT")
    ]
    if len(selected) != 1:
        raise InferenceError(
            "Expected exactly one saved DT result row for combined/DCT4/R-form4."
        )

    expected = selected.iloc[0]
    expected_confusion = np.array(
        [
            [int(expected["test_TN"]), int(expected["test_FP"])],
            [int(expected["test_FN"]), int(expected["test_TP"])],
        ]
    )
    observed_accuracy = float(accuracy_score(actual, predicted))
    observed_precision = float(precision_score(actual, predicted, pos_label=1, zero_division=0))
    observed_recall = float(recall_score(actual, predicted, pos_label=1, zero_division=0))
    observed_f1 = float(f1_score(actual, predicted, pos_label=1, zero_division=0))

    metrics_match = all(
        np.isclose(observed, float(expected[column]), rtol=0, atol=1e-12)
        for observed, column in (
            (observed_accuracy, "test_Accuracy"),
            (observed_precision, "test_Precision"),
            (observed_recall, "test_Recall"),
            (observed_f1, "test_F1-score"),
        )
    )
    confusion_matches = np.array_equal(observed_confusion, expected_confusion)
    matrix = tuple(tuple(int(value) for value in row) for row in observed_confusion)
    if not metrics_match or not confusion_matches:
        return ValidationReport(
            passed=False,
            message=(
                "Saved-model predictions do not exactly reproduce the selected "
                "configuration's stored test metrics and confusion counts."
            ),
            accuracy=observed_accuracy,
            confusion=matrix,
        )

    return ValidationReport(
        passed=True,
        message=(
            "Saved model and scaler reproduce the stored test accuracy, "
            "precision, recall, F1, and confusion counts."
        ),
        accuracy=observed_accuracy,
        confusion=matrix,
    )
