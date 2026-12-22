"""Five-model ensemble used in submissions 2 and 3 (public 0.70), kept for comparison."""
import numpy as np

from pipeline import BoostedSurvival, rank_average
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
