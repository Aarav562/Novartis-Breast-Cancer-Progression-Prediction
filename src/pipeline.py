"""Features, models and prediction for the Novartis PFS ranking task.

Self-contained (numpy / pandas / scipy / xgboost only) because it is embedded
verbatim in the offline Kaggle notebook by src/build_notebook.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata

TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]

# Plausible physiological limits; values outside are treated as recording errors.
LIMITS = {
    "HRTRATE": (30, 200), "DIABP": (30, 150), "SYSBP": (60, 260),
    "WEIGHT": (30, 200), "HEIGHT": (120, 210),
    "QTCFTIME": (300, 600), "EGHEARTRAT": (30, 200),
}

# How much gets written down differs between a registry and a trial, so these
# features are the likeliest to change meaning on STUDYTYPE 1.
COLLECTION_DEPENDENT = ["log_mh", "log_cm"]


def load_split(root, split):
    root = Path(root)
    main = pd.read_csv(root / f"{split}.csv")
    return main, {t: pd.read_csv(root / split / f"{t}.csv") for t in TABLES}


def numeric(df):
    """Empty CSVs load as text, which breaks arithmetic."""
    return df.astype({c: float for c in df if c != "USUBJID"})


def _baseline_and_last(df, day, cols, ids):
    """Baseline (last value at day <= 0), latest value, and change between them."""
    df = df.sort_values(["USUBJID", day], kind="stable")
    out = {}
    for c in cols:
        d = df[["USUBJID", day, c]].dropna(subset=[c])
        if c in LIMITS:
            d = d[d[c].between(*LIMITS[c])]
        last = d.groupby("USUBJID")[c].last().reindex(ids)
        base = d[d[day] <= 0].groupby("USUBJID")[c].last().reindex(ids)
        followed = d[d[day] > 0].groupby("USUBJID")[c].last().reindex(ids)
        out[f"{c}_base"], out[f"{c}_last"] = base, last
        out[f"{c}_chg"] = followed - base
    return pd.DataFrame(out, index=ids)


def build_features(main, tables):
    m = main.set_index("USUBJID")
    ids = m.index
    tables = {k: numeric(v) for k, v in tables.items()}
    X = pd.DataFrame(index=ids)

    # Baseline disease and demographics
    X["age"] = m.AGEGROUP
    X["premeno"] = (m.MENOSTAT == 1).astype(float).where(m.MENOSTAT.notna())
    X["stage_init"] = m.STAGEINIT
    X["de_novo"] = (m.STAGEINIT == 8).astype(float).where(m.STAGEINIT.notna())
    X["log_yrs_dx"] = np.log1p((-m.STAGEINITDAY).clip(lower=0) / 365.25)
    X["meta"], X["loc"] = m.META, m.LOC
    for i in range(1, 7):
        X[f"site{i}"] = m[f"METALOC{i}"]
    X["n_sites"] = m[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1)
    for i in range(1, 4):
        X[f"rec{i}"] = m[f"RECSTATUS{i}"]
    X["grade"] = m.HISTGRAD.where(m.HISTGRAD != 99)
    # THERAPY5 is all zero in train, so nothing can be learned about it.
    for i in range(1, 5):
        X[f"therapy{i}"] = m[f"THERAPY{i}"]

    # On-treatment safety. Blank dose action means none was recorded.
    X["dose_action1"] = (m.AEACNRIB == 1).astype(float)
    X["dose_action2"] = (m.AEACNRIB == 2).astype(float)
    X["any_sae"] = (m.SAECOUNT > 0).astype(float)
    X["log_ctc"] = np.log1p(m.CTCCOUNT)
    X["ctc_soc7"] = (m.CTCSOC_7.fillna(0) > 0).astype(float)
    X["ctc_soc1"] = (m.CTCSOC_1.fillna(0) > 0).astype(float)
    X["log_mh"], X["log_cm"] = np.log1p(m.MHCOUNT), np.log1p(m.CMCOUNT)

    # Longitudinal tables
    X = X.join(_baseline_and_last(tables["ECOG"], "ECOGDAY", ["ECOG"], ids))
    vs = _baseline_and_last(
        tables["VS"], "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"], ids)
    X["bmi"] = vs.WEIGHT_last / (vs.HEIGHT_last / 100) ** 2
    X["weight_pct"] = 100 * vs.WEIGHT_chg / vs.WEIGHT_base
    X["hr_last"], X["sbp_last"] = vs.HRTRATE_last, vs.SYSBP_last
    ecg = _baseline_and_last(tables["ECG"], "ECGDAY", ["QTCFTIME"], ids)
    X["qtcf_last"], X["qtcf_chg"] = ecg.QTCFTIME_last, ecg.QTCFTIME_chg
    X = X.join(_baseline_and_last(tables["QS1"], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], ids))
    X = X.join(_baseline_and_last(tables["QS2"], "QSDAY", ["SCORE4", "SCORE5"], ids))

    # Prior therapy. No rows means no confirmed prior therapy, hence zero.
    def count(df, mask=None):
        d = df if mask is None else df[mask]
        return d.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float)

    pm = tables["PriorMED"]
    X["pm_n"] = count(pm).clip(upper=6)
    for k in range(1, 7):
        X[f"pm_class{k}"] = (count(pm, pm.PTMEDNAM == k) > 0).astype(float)
    X["pm_adjuvant"] = (count(pm, pm.PTMEDSET == 1) > 0).astype(float)
    X["pm_neoadj"] = (count(pm, pm.PTMEDSET == 2) > 0).astype(float)
    X["pm_other_set"] = (count(pm, pm.PTMEDSET == 3) > 0).astype(float)
    X["pm_progressed"] = (
        count(pm, (pm.PTMEDREAS == 1) | (pm.PTMEDBRESP == 4)) > 0).astype(float)
    end = pm.groupby("USUBJID").PTMEDENDDAY.max().reindex(ids)
    X["log_yrs_off_tx"] = np.log1p((-end).clip(lower=0) / 365.25)
    X["recent_tx"] = (end > -365).astype(float)

    pr = tables["PriorRAD"]
    X["rad_any"] = (count(pr) > 0).astype(float)
    X["rad_other_set"] = (count(pr, pr.RADIOSET == 3) > 0).astype(float)
    ps = tables["PriorSUR"]
    X["sur_any"] = (count(ps) > 0).astype(float)
    X["sur_residual"] = (count(ps, ps.SURGERYRESIDIS == 1) > 0).astype(float)
    return X.astype(float)


class Prep:
    """Median imputation, then optional scaling, fitted on training rows only."""

    def __init__(self, scale):
        self.scale = scale

    def fit(self, X):
        self.med = X.median().fillna(0)
        Z = X.fillna(self.med)
        self.mu, self.sd = Z.mean(), Z.std()
        # A column with almost no variation cannot be estimated.
        self.cols = [c for c in X if self.sd[c] > 0.05]
        return self

    def transform(self, X):
        Z = X.fillna(self.med)[self.cols]
        if self.scale:
            Z = ((Z - self.mu[self.cols]) / self.sd[self.cols]).clip(-4, 4)
        return Z.to_numpy(float)


class RidgeCox:
    """Cox proportional hazards, Breslow ties, L2 penalty, Newton's method.

    Minimises -loglik/n + (penalty/2)*||beta||^2 on standardised features.
    """

    def __init__(self, penalty=0.1):
        self.penalty = penalty

    def fit(self, X, time, event):
        self.prep = Prep(scale=True).fit(X)
        order = np.argsort(-np.asarray(time), kind="stable")
        Z = self.prep.transform(X)[order]
        t, e = np.asarray(time)[order], np.asarray(event)[order].astype(bool)
        n, p = Z.shape
        # Index of the last member of each event's risk set (everyone with T >= t)
        stop = (np.searchsorted(-t, -t, side="right") - 1)[e]

        def loglik(b):
            eta = Z @ b
            s0 = np.logaddexp.accumulate(eta)
            return (eta[e].sum() - s0[stop].sum()) / n - self.penalty / 2 * b @ b

        b, cur = np.zeros(p), None
        cur = loglik(b)
        for _ in range(50):
            eta = Z @ b
            w = np.exp(eta - eta.max())
            s0 = np.cumsum(w)[stop]
            mean = np.cumsum(w[:, None] * Z, axis=0)[stop] / s0[:, None]
            grad = (Z[e].sum(0) - mean.sum(0)) / n - self.penalty * b
            # Sum over events of E[zz'] = sum_i w_i c_i z_i z_i'
            c = np.zeros(n)
            np.add.at(c, stop, 1 / s0)
            c = np.cumsum(c[::-1])[::-1]
            hess = ((Z * (w * c)[:, None]).T @ Z - mean.T @ mean) / n
            step = np.linalg.solve(hess + self.penalty * np.eye(p), grad)
            size = 1.0
            while size > 1e-6 and loglik(b + size * step) < cur - 1e-12:
                size /= 2
            b = b + size * step
            new = loglik(b)
            if abs(new - cur) < 1e-10:
                break
            cur = new
        self.coef = pd.Series(b, index=self.prep.cols)
        return self

    def predict(self, X):
        return self.prep.transform(X) @ self.coef.to_numpy()


class BoostedSurvival:
    """XGBoost with a Cox or accelerated-failure-time (AFT) objective."""

    def __init__(self, objective="cox", rounds=200, depth=2, eta=0.03,
                 min_child=10.0, seeds=1, nthread=1):
        self.objective, self.rounds, self.seeds = objective, rounds, seeds
        self.params = dict(
            max_depth=depth, eta=eta, min_child_weight=min_child, subsample=0.7,
            colsample_bytree=0.4, reg_lambda=5.0, tree_method="hist",
            nthread=nthread, verbosity=0)
        if objective == "cox":
            self.params["objective"] = "survival:cox"
        else:
            self.params.update(
                objective="survival:aft", aft_loss_distribution="logistic",
                aft_loss_distribution_scale=0.8)

    def fit(self, X, time, event):
        # Imputed rather than native missing handling: otherwise trees learn
        # what missingness means in the registry, which need not hold in a trial.
        self.prep = Prep(scale=False).fit(X)
        Z = self.prep.transform(X)
        t, e = np.asarray(time, float), np.asarray(event).astype(bool)
        if self.objective == "cox":
            d = xgb.DMatrix(Z, label=np.where(e, t, -t))
            params = self.params
        else:
            d = xgb.DMatrix(Z)
            d.set_float_info("label_lower_bound", t)
            d.set_float_info("label_upper_bound", np.where(e, t, np.inf))
            params = dict(self.params, base_score=float(np.median(t)))
        self.models = [xgb.train(dict(params, seed=s), d, self.rounds)
                       for s in range(self.seeds)]
        return self

    def predict(self, X):
        d = xgb.DMatrix(self.prep.transform(X))
        margin = np.mean([m.predict(d, output_margin=True) for m in self.models], axis=0)
        return margin if self.objective == "cox" else -margin  # AFT predicts time


def rank_average(preds, groups=None):
    """Mean of within-group ranks scaled to (0, 1]. Groups are STUDYTYPE strata."""
    preds = [np.asarray(p) for p in preds]
    groups = np.zeros(len(preds[0])) if groups is None else np.asarray(groups)
    out = np.empty(len(preds[0]))
    for g in np.unique(groups):
        i = groups == g
        out[i] = np.mean([rankdata(p[i]) / i.sum() for p in preds], axis=0)
    return out


# Chosen by src/run_cv.py tune. Depth 1 and 2 score the same within noise; depth 2
# is kept because it can use interactions, which the Cox model cannot.
COX = dict(penalty=0.3)
GB_COX = dict(objective="cox", rounds=100, depth=2, min_child=10.0)
GB_AFT = dict(objective="aft", rounds=100, depth=2, min_child=10.0)


def fit_predict_v1(X, time, event, X_test, groups, seeds=10, nthread=4):
    """First submission (public score 0.71), kept for comparison. See ensemble.py."""
    X, X_test = (F.drop(columns=COLLECTION_DEPENDENT) for F in (X, X_test))
    cox = RidgeCox(**COX).fit(X, time, event).predict(X_test)
    gbs = [BoostedSurvival(**c, seeds=seeds, nthread=nthread).fit(X, time, event).predict(X_test)
           for c in (GB_COX, GB_AFT)]
    # The two boosted models are averaged first so Cox keeps half the weight.
    return rank_average([cox, rank_average(gbs, groups)], groups)
