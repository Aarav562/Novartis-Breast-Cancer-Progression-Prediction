"""Submissions 5 and 6 (both public 0.71): our broad blend, and the public blend plus our models.

Every part ranks the patients of one study type at a time; ranks are then averaged.
"""
import numpy as np

from broad import broad_parts, build_broad_features
from compact import pca_risk
from history_features import build_history_features
from pipeline import build_features, fit_predict_v1, load_split, rank_average
from pseudo import RMSTRanker
from public_blend import PublicBlend

# Set before scoring, not tuned.
ANCHOR = dict(public=0.6, ours=0.2, rmst=0.2)

# Submission 5 (public 0.71), now the "ours" part. Disease-history features are capped at
# 20% because every submission led by them fell from 0.71 to 0.70.
WEIGHTS = dict(panel=0.4, simple=0.2, horizons=0.2, history=0.2)
PANEL = ("ridge", "boosted", "trees", "clinical")


def weighted_ranks(parts, weights, groups=None):
    # Rounding turns scores that differ only by floating-point noise into proper ties.
    total = sum(w * rank_average([np.round(parts[n], 9)], groups) for n, w in weights.items())
    return rank_average([np.round(total, 9)], groups)


def blend(parts, groups=None, weights=WEIGHTS):
    panel = rank_average([np.round(parts[n], 9) for n in PANEL], groups)
    return weighted_ranks(dict(parts, panel=panel), weights, groups)


def submission_5(X, train, train_tables, X_test, test, test_tables, seeds=3, jobs=4):
    y, study = (train.PROGRESSDAY, train.PROGRESS), test.STUDYTYPE
    parts = broad_parts(X, *y, X_test, seeds=seeds, jobs=jobs)
    parts["simple"] = fit_predict_v1(build_features(train, train_tables), *y,
                                     build_features(test, test_tables), study, nthread=jobs)
    parts["history"] = pca_risk(build_history_features(train, train_tables), *y,
                                build_history_features(test, test_tables))
    return blend(parts, study)


def rmst_columns(X):
    """Clinical columns without minima, maxima, means and slopes, which depend on visit counts."""
    return [c for c in X if c.startswith(("p_", "h_", "f_"))
            and not c.endswith(("_min", "_max", "_mean", "_slope", "_first"))
            and (X[c].fillna(0) != X[c].fillna(0).mode().iloc[0]).sum() >= 10]


def public_ranks(train, train_tables, test, test_tables, repeats=10):
    model = PublicBlend().fit(train, train_tables, train.PROGRESSDAY.to_numpy(float),
                              train.PROGRESS.to_numpy(int), repeats=repeats)
    print("public blend, seconds per part:", model.seconds, flush=True)
    out = np.full(len(test), np.nan)
    for study, name in ((1, "trial"), (2, "registry")):
        rows = np.flatnonzero(test.STUDYTYPE == study)
        if len(rows):
            part = test.iloc[rows].reset_index(drop=True)
            tables = {k: t[t.USUBJID.isin(part.USUBJID)].reset_index(drop=True)
                      for k, t in test_tables.items()}
            out[rows] = model.predict(part, tables, name)
    return out


def fit_predict(train, train_tables, test, test_tables, seeds=3, jobs=4, repeats=10):
    X, X_test = (build_broad_features(*d) for d in ((train, train_tables), (test, test_tables)))
    cols = rmst_columns(X)
    parts = dict(
        ours=submission_5(X, train, train_tables, X_test, test, test_tables, seeds, jobs),
        rmst=RMSTRanker(jobs=jobs).fit(X[cols], train.PROGRESSDAY, train.PROGRESS)
                                  .predict(X_test[cols]),
        public=public_ranks(train, train_tables, test, test_tables, repeats))
    return weighted_ranks(parts, ANCHOR, test.STUDYTYPE)
