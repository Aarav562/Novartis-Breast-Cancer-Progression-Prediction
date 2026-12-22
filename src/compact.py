"""PCA version of the disease-history model, which has far less room to overfit."""
import numpy as np
import pandas as pd

from pipeline import RidgeCox
from rankers import Gaussianize


class PCACox:
    """Keep the k directions in which patients vary most, then fit a Cox model on those.

    PCA is the SVD of centred data, so this is also the "SVD" of the feature table.
    It never looks at outcomes, so it cannot overfit to them.
    """

    def __init__(self, k, penalty=0.03):
        self.k, self.penalty = k, penalty

    def _scores(self, X):
        return pd.DataFrame(self.prep.transform(X) @ self.V).add_prefix("pc")

    def fit(self, X, time, event):
        self.prep = Gaussianize().fit(X)
        self.V = np.linalg.svd(self.prep.transform(X), full_matrices=False)[2][:self.k].T
        self.cox = RidgeCox(self.penalty).fit(self._scores(X), time, event)
        return self

    def predict(self, X):
        return self.cox.predict(self._scores(X))


def pca_risk(X, time, event, X_test):
    """Mean of a 10- and a 20-component model, so the result does not hinge on one k."""
    return np.mean([PCACox(k).fit(X, time, event).predict(X_test) for k in (10, 20)], axis=0)
