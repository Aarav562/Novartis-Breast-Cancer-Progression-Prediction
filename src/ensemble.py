"""Current submission, which treats the two study types differently.

Registry patients (STUDYTYPE 2) get linear and tree-based rankers on the disease-history
features, which cross-validation supports. Trial patients (STUDYTYPE 1) get the simpler
first-submission model: there are no labelled trial patients to validate the new features
on, and using them for everyone lowered the public score from 0.71 to 0.70.
"""
import numpy as np

from history_features import build_history_features
from pipeline import BoostedSurvival, build_features, fit_predict_v1, load_split, rank_average
from rankers import Horizons, KernelCox, PairwiseLinear

# Settings chosen on the tuning folds (seeds 1000+), not on the reporting folds.
LINEAR = ("kernel_cox", "pairwise")
TREES = ("horizons", "xgb_aft", "xgb_cox")


def predict_parts(X, time, event, X_test, seeds=1, jobs=1):
    """Fit every member on (X, time, event) and return its predictions for X_test."""
    def run(model):
        return model.fit(X, time, event).predict(X_test)

    return dict(
        kernel_cox=run(KernelCox(penalty=0.02, quad=0.5)),
        pairwise=run(PairwiseLinear(penalty=1.0)),
        horizons=np.mean([run(Horizons(trees=250, seed=s, jobs=jobs)) for s in range(seeds)], axis=0),
        xgb_aft=run(BoostedSurvival("aft", 300, 2, seeds=2 * seeds, nthread=jobs)),
        xgb_cox=run(BoostedSurvival("cox", 300, 2, seeds=2 * seeds, nthread=jobs)),
    )


def blend(parts, groups=None):
    """Half linear, half trees, equal weights within each. Weights are not tuned."""
    halves = [rank_average([parts[k] for k in names], groups) for names in (LINEAR, TREES)]
    return rank_average(halves, groups)


def fit_predict(train, train_tables, test, test_tables, seeds=5, jobs=4):
    """Predict each study type with its own model. Ranks are only compared within a type."""
    y = train.PROGRESSDAY, train.PROGRESS
    trial = fit_predict_v1(build_features(train, train_tables), *y,
                           build_features(test, test_tables), test.STUDYTYPE)
    registry = blend(
        predict_parts(build_history_features(train, train_tables), *y,
                      build_history_features(test, test_tables), seeds=seeds, jobs=jobs),
        test.STUDYTYPE)
    return np.where(test.STUDYTYPE == 1, trial, registry)
