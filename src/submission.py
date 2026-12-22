"""Current submission. Each study type is ranked separately, so each gets its own model."""
import numpy as np

from compact import pca_risk
from history_features import build_history_features
from pipeline import build_features, fit_predict_v1, load_split, rank_average


def fit_predict(train, train_tables, test, test_tables):
    """Registry (STUDYTYPE 2): PCA model. Trial (1): PCA averaged with submission 1.

    PCA matches the big ensemble in cross-validation with a quarter of its overfitting
    gap. No trial patients are labelled, so there the proven simple model keeps half.
    """
    y, study = (train.PROGRESSDAY, train.PROGRESS), test.STUDYTYPE
    pca = rank_average([pca_risk(build_history_features(train, train_tables), *y,
                                 build_history_features(test, test_tables))], study)
    simple = fit_predict_v1(build_features(train, train_tables), *y,
                            build_features(test, test_tables), study)
    return np.where(study == 1, rank_average([pca, simple], study), pca)
