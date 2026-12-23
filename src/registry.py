"""Model for registry patients only (STUDYTYPE 2).

Two views of the same patients, five learners each. The textbook view has a plain medical
reason for every column. The history view scores higher in cross-validation, but its feature
ideas were chosen by others on these same patients, so it gets no more than an equal say.
"""
import numpy as np

from history_features import build_history_features
from pipeline import COLLECTION_DEPENDENT, BoostedSurvival, build_features, rank_average
from pseudo import RMSTRanker
from rankers import Horizons, KernelCox, PairwiseLinear

# Heart rate, blood pressure, ECG, BMI, side-effect counts and single-reading changes:
# dropping them raised cross-validation from 0.626 to 0.632.
NOISY = ("hr_", "sbp", "qtcf", "bmi", "any_sae", "log_ctc", "ctc_")
# How recently she was treated or relapsed, resistance to earlier treatment, and spread.
TEXTBOOK = ["pm_end_recency_1y", "pm_start_recency_2y", "dx_recency_3y", "relapse_within_5y",
            "pm_resistant", "n_visceral", "only_site2", "site4_relapsed"]


def textbook_view(main, tables, history):
    X = build_features(main, tables).drop(columns=COLLECTION_DEPENDENT)
    noisy = [c for c in X if c.startswith(NOISY)
             or (c.endswith(("_chg", "_base")) and not c.startswith("ECOG"))]
    return X.drop(columns=noisy).join(history[TEXTBOOK])


def registry_views(main, tables):
    history = build_history_features(main, tables)
    return dict(textbook=textbook_view(main, tables, history), history=history)


def view_risk(X, time, event, X_test, seeds=1, jobs=1):
    """Half linear models, half tree-based and mixed ones, averaged by rank."""
    def fit(model):
        return np.round(model.fit(X, time, event).predict(X_test), 9)
    linear = rank_average([fit(KernelCox(0.02, 0.5)), fit(PairwiseLinear(1.0))])
    trees = rank_average([
        np.mean([fit(Horizons(trees=250, seed=s, jobs=jobs)) for s in range(seeds)], axis=0),
        fit(BoostedSurvival("aft", 300, 2, seeds=2 * seeds, nthread=jobs)),
        fit(RMSTRanker(jobs=jobs))])
    return rank_average([linear, trees])


def registry_risk(views, time, event, views_test, seeds=1, jobs=1):
    return {n: view_risk(views[n], time, event, views_test[n], seeds, jobs) for n in views}
