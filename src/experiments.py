"""Other ways to limit overfitting, compared by `run_cv.py overfit`. None beat PCA.

Every transformation is learned from the training rows only.
"""
import numpy as np

from pipeline import RidgeCox
from rankers import Gaussianize

# Fixed from published prognostic factors before scoring anything: liver and visceral
# spread, bone-only disease, grade, low PR, short treatment-free interval, endocrine
# resistance, drug partner, plus standard patient descriptors.
CLINICAL = ["site4", "n_visceral", "n_sites", "only_site2", "grade_high", "pr_neg",
            "de_novo", "dx_recency_3y", "pm_any", "pm_end_recency_1y", "pm_resistant",
            "ecog_last", "age", "meno", "therapy1", "therapy2", "qol_reserve"]

COUNT_BLOCKS = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")


def martingale_residual(time, event):
    """Observed minus expected events: positive if a patient progressed early."""
    t, e = np.asarray(time, float), np.asarray(event, float)
    _, inv = np.unique(t, return_inverse=True)
    at_risk = np.cumsum(np.bincount(inv)[::-1])[::-1]
    return e - np.cumsum(np.bincount(inv, e) / at_risk)[inv]


class PLSRisk:
    """Partial least squares: like PCA, but directions are chosen to track the outcome."""

    def __init__(self, k):
        self.k = k

    def fit(self, X, time, event):
        from sklearn.cross_decomposition import PLSRegression
        self.prep = Gaussianize().fit(X)
        self.m = PLSRegression(self.k, scale=False).fit(
            self.prep.transform(X), martingale_residual(time, event))
        return self

    def predict(self, X):
        return np.ravel(self.m.predict(self.prep.transform(X)))


class ElasticNetRisk:
    """L1 + L2 penalty, which sets the weights of weak features to exactly zero."""

    def __init__(self, alpha, l1=0.5):
        self.alpha, self.l1 = alpha, l1

    def fit(self, X, time, event):
        from sklearn.linear_model import ElasticNet
        self.prep = Gaussianize().fit(X)
        self.m = ElasticNet(alpha=self.alpha, l1_ratio=self.l1).fit(
            self.prep.transform(X), martingale_residual(time, event))
        return self

    def predict(self, X):
        return self.m.predict(self.prep.transform(X))


class SubspaceCox:
    """Average many Cox models, each on resampled patients and a random third of features."""

    def __init__(self, bags=30, share=0.33, penalty=0.3, seed=0):
        self.bags, self.share, self.penalty, self.seed = bags, share, penalty, seed

    def fit(self, X, time, event):
        g = np.random.default_rng(self.seed)
        t, e = np.asarray(time), np.asarray(event)
        self.models = []
        for _ in range(self.bags):
            cols = list(g.choice(X.columns, max(3, round(self.share * X.shape[1])), replace=False))
            i = g.choice(len(X), round(0.7 * len(X)), replace=False)
            self.models.append((cols, RidgeCox(self.penalty).fit(X.iloc[i][cols], t[i], e[i])))
        return self

    def predict(self, X):
        return np.mean([m.predict(X[c]) for c, m in self.models], axis=0)


class CountSVDCox:
    """Compress ~250 sparse event-count columns to k SVD components beside the main features."""

    def __init__(self, k, penalty=0.3):
        self.k, self.penalty = k, penalty

    def _join(self, X):
        is_count = X.columns.str.startswith(COUNT_BLOCKS)
        comp = np.log1p(X.loc[:, is_count].fillna(0).to_numpy()) @ self.V
        return X.loc[:, ~is_count].assign(**{f"svd{i}": comp[:, i] for i in range(self.k)})

    def fit(self, X, time, event):
        C = np.log1p(X.loc[:, X.columns.str.startswith(COUNT_BLOCKS)].fillna(0).to_numpy())
        self.V = np.linalg.svd(C, full_matrices=False)[2][:self.k].T
        self.cox = RidgeCox(self.penalty).fit(self._join(X), time, event)
        return self

    def predict(self, X):
        return self.cox.predict(self._join(X))
