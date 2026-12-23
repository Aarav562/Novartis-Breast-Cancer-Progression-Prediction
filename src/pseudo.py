"""Rankers trained on progression-free time, with an estimate standing in for censored patients.

Each patient's pseudo-value measures how much they move the average progression-free time
within a horizon (restricted mean survival time, RMST), found by leaving them out of the
Kaplan-Meier curve. Ordinary regressors can then learn from everyone. The idea of using it
here comes from AlekseiProvorov and dxeeeee's public notebooks; the code is our own.
"""
import numpy as np

from rankers import Gaussianize

LANDMARK = 99  # follow-up is counted from the end of the observation window
HORIZONS = (365, 730, 1095)


def rmst_pseudo_values(time, event, horizon):
    t = np.asarray(time, float) - LANDMARK
    e = np.asarray(event).astype(bool)
    n, grid = len(t), np.unique(t[e & (t < horizon)])
    at_risk = t[:, None] >= grid
    failed = (t[:, None] == grid) & e[:, None]
    width = np.diff(np.r_[0.0, grid, horizon])

    def area(risk, events):
        rate = np.divide(events, risk, out=np.zeros(risk.shape), where=risk > 0)
        curve = np.cumprod(1 - rate, axis=-1)
        return width[0] + curve @ width[1:]
    risk, events = at_risk.sum(0), failed.sum(0)
    return n * area(risk, events) - (n - 1) * area(risk - at_risk, events - failed)


class RMSTRanker:
    """Ridge, extra trees, boosted trees and a support-vector model, averaged over horizons."""

    def __init__(self, horizons=HORIZONS, seed=0, jobs=1):
        self.horizons, self.seed, self.jobs = horizons, seed, jobs

    def _models(self, n, p, seed):
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.svm import SVR
        return [Ridge(alpha=0.3 * n),
                ExtraTreesRegressor(300, min_samples_leaf=12, max_features=0.35,
                                    random_state=seed, n_jobs=self.jobs),
                HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=6, min_samples_leaf=25,
                                              learning_rate=0.04, l2_regularization=8,
                                              random_state=seed),
                SVR(C=0.35, epsilon=0.1, gamma=0.25 / p)]

    def fit(self, X, time, event):
        self.prep = Gaussianize().fit(X)
        Z, self.members = self.prep.transform(X), []
        for k, h in enumerate(self.horizons):
            y = rmst_pseudo_values(time, event, h)
            y = (y - y.mean()) / y.std()
            for m in self._models(*Z.shape, self.seed + k):
                m.fit(Z, y)
                self.members.append((m, m.predict(Z).std() + 1e-9))
        return self

    def predict(self, X):
        """Members are put on the same scale (from training) before averaging."""
        Z = self.prep.transform(X)
        return -np.mean([m.predict(Z) / sd for m, sd in self.members], axis=0)
