from pathlib import Path
import sys


MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from run_experiment import classification_model, regression_model


def test_paper_classification_hyperparameters_are_applied():
    tree = classification_model("DT", 17, seed=2021, scale_model_input=False)
    svm = classification_model("SVM", 0.4, seed=2021, scale_model_input=False)
    assert tree.min_samples_leaf == 17
    assert svm.kernel == "linear"
    assert svm.C == 0.4


def test_paper_regression_hyperparameters_are_applied():
    tree = regression_model("DT", seed=2021, rf_trees=100, scale_model_input=False)
    svr = regression_model("SVR", seed=2021, rf_trees=100, scale_model_input=False)
    forest = regression_model("RF", seed=2021, rf_trees=100, scale_model_input=False)
    assert tree.min_samples_leaf == 20
    assert svr.kernel == "rbf"
    assert svr.C == 0.1
    assert forest.n_estimators == 100
