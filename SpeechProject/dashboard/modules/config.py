from pathlib import Path


DASHBOARD_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DASHBOARD_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
FEATURES_DIR = PROJECT_ROOT / "features"

RESULTS_DIR = (
    PROJECT_ROOT
    / "data"
    / "results"
    / "specstrides_200_specwindowsecs_5"
)
CLASSIFICATION_DIR = RESULTS_DIR / "classification"
REGRESSION_RUNS_DIR = RESULTS_DIR / "regression_runs"
ML_REGRESSION_DIR = REGRESSION_RUNS_DIR / "ml_regression_20261225_125201"
STATISTICAL_REGRESSION_DIR = (
    REGRESSION_RUNS_DIR / "statistical_regression_20261225_220339"
)

TRAIN_FEATURES_CSV = (
    PROJECT_ROOT
    / "data"
    / "train_csv_specstrides_200_specwindowsecs_5"
    / "dct_num_4_num_R_form_4_combined.csv"
)
TEST_FEATURES_CSV = (
    PROJECT_ROOT
    / "data"
    / "test_csv_specstrides_200_specwindowsecs_5"
    / "dct_num_4_num_R_form_4_combined.csv"
)
DT_RESULTS_CSV = RESULTS_DIR / "classification_dt_combined_results.csv"
SVC_RESULTS_CSV = RESULTS_DIR / "classification_svc_combined_results.csv"

SELECTED_MODEL_DIR = (
    CLASSIFICATION_DIR
    / "num_R_form_4"
    / "dct_num_4"
    / "feat_type_combined"
)
SELECTED_DT_MODEL = SELECTED_MODEL_DIR / "best_DT_model.pkl"
SELECTED_SCALER = SELECTED_MODEL_DIR / "scaler_SVC.pkl"
SELECTED_DT_SHAP_BAR = SELECTED_MODEL_DIR / "best_DT_shap_bar.png"
SELECTED_DT_SHAP_BEESWARM = SELECTED_MODEL_DIR / "best_DT_shap_beeswarm.png"
SELECTED_DT_SHAP_VALUES = SELECTED_MODEL_DIR / "best_DT_shap_values.pkl"

SPEC_WINDOW_SECS = 5
SPEC_STRIDES = 200
DCT_NUM = 4
NUM_R_FORM = 4
TRAINING_SAMPLE_RATE = 44_100
