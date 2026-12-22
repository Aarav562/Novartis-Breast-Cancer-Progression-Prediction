"""Current submission: a rank blend led by broad clinical models, the same for both studies."""
import numpy as np

from broad import broad_parts, build_broad_features
from compact import pca_risk
from history_features import build_history_features
from pipeline import build_features, fit_predict_v1, load_split, rank_average

# Set before scoring, not tuned. Disease-history features are capped at 20% because every
# submission led by them fell from 0.71 to 0.70, and the author of "Novartis Day 100 Risk
# Set" saw the same when changing only the registry model.
WEIGHTS = dict(panel=0.4, simple=0.2, horizons=0.2, history=0.2)
PANEL = ("ridge", "boosted", "trees", "clinical")


def blend(parts, groups=None, weights=WEIGHTS):
    # Rounding turns scores that differ only by floating-point noise into proper ties.
    parts = {n: np.round(p, 9) for n, p in parts.items()}
    ranks = dict(panel=rank_average([parts[n] for n in PANEL], groups),
                 **{n: parts[n] for n in ("simple", "horizons", "history")})
    total = sum(w * rank_average([ranks[n]], groups) for n, w in weights.items())
    return rank_average([np.round(total, 9)], groups)


def fit_predict(train, train_tables, test, test_tables, seeds=3, jobs=4):
    y, study = (train.PROGRESSDAY, train.PROGRESS), test.STUDYTYPE

    def both(build):
        return build(train, train_tables), build(test, test_tables)
    X, X_test = both(build_broad_features)
    parts = broad_parts(X, *y, X_test, seeds=seeds, jobs=jobs)
    X, X_test = both(build_features)
    parts["simple"] = fit_predict_v1(X, *y, X_test, study, nthread=jobs)
    X, X_test = both(build_history_features)
    parts["history"] = pca_risk(X, *y, X_test)
    return blend(parts, study)
