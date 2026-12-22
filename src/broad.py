"""Broad clinical panel: summarise everything recorded, then let four model types vote.

The recipe (wide summaries; ridge Cox, boosted Cox and extra trees on martingale
residuals; a boosted model without vitals or labs) follows public notebooks that scored
0.71: "Breasts and Hope" by prvsiyan and "Clinical Cox + Domain Ranks" by Kaliden Aiarys,
as tested in "Novartis Day 100 Risk Set". The code is written from scratch.
"""
import numpy as np
import pandas as pd

from pipeline import LIMITS, BoostedSurvival, Prep, RidgeCox, numeric
from rankers import Horizons, martingale_residual

COUNT_BLOCKS = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
# PR and QRS intervals are left out because the trial never records them.
MEASURED = {
    "VS": ("VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"]),
    "ECOG": ("ECOGDAY", ["ECOG"]),
    "ECG": ("ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]),
    "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
    "QS2": ("QSDAY", ["SCORE4", "SCORE5"]),
}


def _over_time(df, day, col, ids):
    """Level, spread and trend of one measurement; same-day repeats are merged first."""
    d = df[["USUBJID", day, col]].dropna()
    if col in LIMITS:
        d = d[d[col].between(*LIMITS[col])]
    d = d.groupby(["USUBJID", day])[col].median().rename("y").reset_index()
    d["x"] = d[day]
    g = d.groupby("USUBJID").y
    out = pd.DataFrame({"first": g.first(), "last": g.last(), "min": g.min(),
                        "max": g.max(), "mean": g.mean()}).reindex(ids)
    dx = d.x - d.groupby("USUBJID").x.transform("mean")
    dy = d.y - g.transform("mean")
    sxx = (dx ** 2).groupby(d.USUBJID).sum()
    out["slope"] = 30 * (dx * dy).groupby(d.USUBJID).sum() / sxx.where(sxx > 0)
    early = d[d.x <= 14].assign(after=lambda z: z.x > 0, gap=lambda z: z.x.abs())
    out["base"] = early.sort_values(["USUBJID", "after", "gap"]).groupby("USUBJID").y.first()
    out["late"] = d[d.x >= 56].groupby("USUBJID").y.last()
    out["change"] = out.late - out.base
    return out.add_prefix(f"{col}_")


def build_broad_features(main, tables):
    """Column prefixes: p_ patient, h_ treatment history, f_ function, m_ measured, c_ counts."""
    m, ids = main.set_index("USUBJID"), pd.Index(main.USUBJID)
    tables = {k: numeric(v) for k, v in tables.items()}
    P = pd.DataFrame(index=ids)
    for c in ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
              *(f"METALOC{i}" for i in range(1, 7)), *(f"RECSTATUS{i}" for i in range(1, 4)),
              *(f"THERAPY{i}" for i in range(1, 5))]:
        P[c.lower()] = m[c]
    P["grade"] = m.HISTGRAD.where(m.HISTGRAD != 99)
    P["de_novo"] = (m.STAGEINIT == 8).astype(float).where(m.STAGEINIT.notna())
    P["log_days_dx"] = np.log1p((-m.STAGEINITDAY).clip(lower=0))
    P["n_sites"] = m[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1, min_count=1)
    P["dose1"], P["dose2"] = (m.AEACNRIB == 1).astype(float), (m.AEACNRIB == 2).astype(float)
    parts = [P.add_prefix("p_")]

    H = pd.DataFrame(index=ids)

    def count(df, mask):
        return mask.groupby(df.USUBJID).sum().reindex(ids, fill_value=0).astype(float)

    pm, pr, ps = tables["PriorMED"], tables["PriorRAD"], tables["PriorSUR"]
    for name, df, start, end in (("med", pm, "PTMEDSTARTDAY", "PTMEDENDDAY"),
                                 ("rad", pr, "RADIOSTARTDAY", "RADIOENDDAY"),
                                 ("sur", ps, "SURGERYDAY", "SURGERYDAY")):
        H[f"{name}_n"] = count(df, df[start].notna() | True)
        g = df.groupby("USUBJID")
        H[f"{name}_since_end"] = np.log1p((-g[end].max()).clip(lower=0)).reindex(ids)
        H[f"{name}_since_first"] = np.log1p((-g[start].min()).clip(lower=0)).reindex(ids)
    for col, df, values in (("PTMEDNAM", pm, range(1, 7)), ("PTMEDSET", pm, (1, 2, 3)),
                            ("RADIOLOC", pr, range(1, 7)), ("RADIOSET", pr, (1, 2, 3)),
                            ("SURGERYRESIDIS", ps, (1, 99))):
        for v in values:
            H[f"{col}_{v}"] = count(df, df[col] == v)
    H["med_progressed"] = count(pm, pm.PTMEDREAS == 1)
    H["med_response_pd"] = count(pm, pm.PTMEDBRESP == 4)
    H["med_recent_metastatic"] = count(pm, (pm.PTMEDSET == 3) & (pm.PTMEDSTARTDAY > -730))
    parts.append(H.add_prefix("h_"))

    vs = tables["VS"].copy()
    height = vs[vs.HEIGHT.between(*LIMITS["HEIGHT"])].groupby("USUBJID").HEIGHT.median()
    vs["BMI"] = vs.WEIGHT / (vs.USUBJID.map(height).astype(float) / 100) ** 2
    for name, (day, cols) in MEASURED.items():
        df, tag = (vs if name == "VS" else tables[name]), "m_" if name in ("VS", "ECG") else "f_"
        parts += [_over_time(df, day, c, ids).add_prefix(tag) for c in cols]
    counts = m[[c for c in m if c.startswith(COUNT_BLOCKS)]].fillna(0)
    totals = m[["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]]
    parts.append(np.log1p(pd.concat([totals, counts], axis=1)).add_prefix("c_"))
    X = pd.concat(parts, axis=1)
    X["m_weight_pct"] = 100 * X.m_WEIGHT_change / X.m_WEIGHT_base
    return X.replace([np.inf, -np.inf], np.nan).astype(float)


class MartingaleTrees:
    """Extra trees predicting how much earlier than expected each patient progressed."""

    def __init__(self, trees=400, leaf=15, share=0.25, seed=0, jobs=1):
        self.args = dict(n_estimators=trees, min_samples_leaf=leaf, max_features=share,
                         random_state=seed, n_jobs=jobs)

    def fit(self, X, time, event):
        from sklearn.ensemble import ExtraTreesRegressor
        self.prep = Prep(scale=False).fit(X)
        self.model = ExtraTreesRegressor(**self.args).fit(
            self.prep.transform(X), martingale_residual(time, event))
        return self

    def predict(self, X):
        return self.model.predict(self.prep.transform(X))


def broad_parts(X, time, event, X_test, seeds=1, jobs=1):
    """Four panel members and the horizon classifiers. Rare columns are dropped using
    the training rows only."""
    varied = [c for c in X if (X[c].fillna(0) != X[c].fillna(0).mode().iloc[0]).sum() >= 10]
    core = [c for c in varied if not c.startswith(tuple("c_" + b for b in COUNT_BLOCKS))]
    clinical = [c for c in core if c.startswith(("p_", "h_", "f_"))]
    models = {
        "ridge": (core, RidgeCox(1.0)),
        "boosted": (varied, BoostedSurvival("cox", 300, 2, 0.02, seeds=2 * seeds, nthread=jobs)),
        "trees": (core, MartingaleTrees(jobs=jobs)),
        "clinical": (clinical, BoostedSurvival("cox", 300, 2, 0.02, seeds=2 * seeds, nthread=jobs)),
    }
    out = {n: f.fit(X[c], time, event).predict(X_test[c]) for n, (c, f) in models.items()}
    out["horizons"] = np.mean([Horizons(days=(180, 365, 550, 730), seed=s, jobs=jobs)
                               .fit(X[clinical], time, event).predict(X_test[clinical])
                               for s in range(seeds)], axis=0)
    return out
