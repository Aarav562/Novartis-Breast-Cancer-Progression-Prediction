"""Extra survival rankers. Each has fit(X, time, event) and predict(X), higher = riskier."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm


class Gaussianize:
    """Median-impute, clip, map skewed columns to normal scores, standardise."""

    def fit(self, X):
        self.med = X.median().fillna(0)
        Z = X.fillna(self.med)
        self.lo, self.hi = Z.quantile(0.01), Z.quantile(0.99)
        Z = Z.clip(self.lo, self.hi, axis=1)
        self.sorted = {c: np.sort(Z[c].to_numpy()) for c in Z if Z[c].nunique() > 10}
        Z = self._scores(Z)
        self.mu, self.sd = Z.mean(), Z.std()
        self.cols = [c for c in Z if self.sd[c] > 0.05]
        return self

    def _scores(self, Z):
        Z = Z.copy()
        for c, v in self.sorted.items():
            r = (np.searchsorted(v, Z[c], "left") + np.searchsorted(v, Z[c], "right")) / 2
            Z[c] = norm.ppf(np.clip((r + 0.5) / (len(v) + 1), 1e-4, 1 - 1e-4))
        return Z

    def transform(self, X):
        Z = self._scores(X.fillna(self.med).clip(self.lo, self.hi, axis=1))
        return ((Z - self.mu) / self.sd)[self.cols].to_numpy(float)


class KernelCox:
    """Cox model on all pairwise feature interactions, through a degree-2 kernel.

    `quad` sets how much weight interactions get relative to straight-line effects.
    """

    def __init__(self, penalty=0.02, quad=0.3):
        self.penalty, self.quad = penalty, quad

    def _kernel(self, A, B):
        lin = A @ B.T / A.shape[1]
        return lin + self.quad * lin ** 2

    def fit(self, X, time, event):
        self.prep = Gaussianize().fit(X)
        o = np.argsort(-np.asarray(time), kind="stable")
        t, e = np.asarray(time, float)[o], np.asarray(event)[o].astype(bool)
        self.Z = self.prep.transform(X)[o]
        K, n = self._kernel(self.Z, self.Z), len(t)
        # Work in the kernel's eigenbasis so the penalty is a plain ridge.
        val, vec = np.linalg.eigh(K)
        ok = val > val[-1] * 1e-8
        B = vec[:, ok] * np.sqrt(val[ok])
        stop = (np.searchsorted(-t, -t, side="right") - 1)[e]
        hits = np.bincount(stop, minlength=n).astype(float)

        def objective(w):
            s = B @ w
            r = np.exp(s - s.max())
            s0 = np.cumsum(r)
            expo = np.cumsum((hits / s0)[::-1])[::-1]
            nll = -(s[e] - s.max()).sum() + (hits * np.log(s0)).sum()
            return (nll / n + self.penalty / 2 * w @ w,
                    B.T @ (r * expo - e) / n + self.penalty * w)

        w = minimize(objective, np.zeros(B.shape[1]), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=200)).x
        self.alpha = vec[:, ok] @ (w / np.sqrt(val[ok]))
        return self

    def predict(self, X):
        return self._kernel(self.prep.transform(X), self.Z) @ self.alpha


class PairwiseLinear:
    """Linear score trained directly on comparable pairs, i.e. on a smooth C-index."""

    def __init__(self, penalty=1.0):
        self.penalty = penalty

    def fit(self, X, time, event):
        self.prep = Gaussianize().fit(X)
        Z = self.prep.transform(X)
        t, e = np.asarray(time, float), np.asarray(event).astype(bool)
        i, j = np.nonzero(e[:, None] & ((t[:, None] < t) | ((t[:, None] == t) & ~e)))
        n, m = len(t), len(i)

        def objective(w):
            s = Z @ w
            d = s[j] - s[i]
            g = expit(d) / m
            grad = np.bincount(j, g, n) - np.bincount(i, g, n)
            return (np.logaddexp(0, d).mean() + self.penalty / 2 * w @ w,
                    Z.T @ grad + self.penalty * w)

        self.w = minimize(objective, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, X):
        return self.prep.transform(X) @ self.w


def martingale_residual(time, event):
    """Observed minus expected events: positive if a patient progressed early."""
    t, e = np.asarray(time, float), np.asarray(event, float)
    _, inv = np.unique(t, return_inverse=True)
    at_risk = np.cumsum(np.bincount(inv)[::-1])[::-1]
    return e - np.cumsum(np.bincount(inv, e) / at_risk)[inv]


def censoring_weight(time, event, at):
    """1 / P(still under observation), from a Kaplan-Meier curve of censoring."""
    t, c = np.asarray(time, float), 1 - np.asarray(event, float)
    u, inv = np.unique(t, return_inverse=True)
    at_risk = np.cumsum(np.bincount(inv)[::-1])[::-1]
    surv = np.r_[1.0, np.cumprod(1 - np.bincount(inv, c) / at_risk)]
    return 1 / np.clip(surv[np.searchsorted(u, at, "left")], 0.2, None)


class Horizons:
    """CatBoost classifiers for "progressed by day h", averaged over several h."""

    def __init__(self, days=(240, 365, 540, 730, 1095), trees=200, depth=3, rate=0.035,
                 l2=15, seed=0, jobs=1):
        self.days = days
        self.args = dict(iterations=trees, depth=depth, learning_rate=rate, l2_leaf_reg=l2,
                         rsm=0.4, random_seed=seed, thread_count=jobs, verbose=False,
                         allow_writing_files=False)

    def fit(self, X, time, event):
        from catboost import CatBoostClassifier
        self.med = X.median().fillna(0)
        Z = X.fillna(self.med).to_numpy()
        t, e = np.asarray(time, float), np.asarray(event).astype(bool)
        self.models = []
        for h in self.days:
            y = e & (t < h)
            use = y | (t >= h)
            w = censoring_weight(t, e, np.minimum(t[use], h))
            self.models.append(CatBoostClassifier(**self.args).fit(Z[use], y[use], sample_weight=w))
        return self

    def predict(self, X):
        Z = X.fillna(self.med).to_numpy()
        return np.mean([m.predict_proba(Z)[:, 1] for m in self.models], axis=0)
