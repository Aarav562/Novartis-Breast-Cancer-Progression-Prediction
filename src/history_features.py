"""Disease-history view: how recently things happened, and how they combine.

The idea of recency and liver-interaction features comes from the public notebook
"Novartis BC V13 Peak 072" (caoyupeng, Apache 2.0). This is an independent, smaller
implementation. Raw blood-pressure, ECG and count columns are left out on purpose:
they did not help in cross-validation and depend on how a study records data.
"""
import numpy as np
import pandas as pd


def _recency(day, tau_years):
    """1 at baseline, decaying towards 0 the longer ago it was; 0 if it never happened."""
    years = (-day).clip(lower=0) / 365.25
    return (1 / (1 + years / tau_years)).fillna(0.0)


def _window(df, day, col, ids):
    """Mean, max, latest and change. Averages are less noisy than single readings."""
    d = df[["USUBJID", day, col]].dropna().sort_values(["USUBJID", day], kind="stable")
    g = d.groupby("USUBJID")[col]
    return (g.mean().reindex(ids), g.max().reindex(ids), g.last().reindex(ids),
            (g.last() - g.first()).reindex(ids))


def build_history_features(main, tables):
    # An empty CSV reads as text columns, which would break the arithmetic below.
    tables = {k: d.astype({c: float for c in d if c != "USUBJID"}) for k, d in tables.items()}
    m = main.set_index("USUBJID")
    ids = m.index
    X = pd.DataFrame(index=ids)

    def flag(cond, known=None):
        out = cond.astype(float)
        return out if known is None else out.where(known)

    # Patient and tumour
    X["age"] = m.AGEGROUP
    X["age_young"], X["age_old"] = flag(m.AGEGROUP <= 2), flag(m.AGEGROUP >= 4)
    X["meno"] = m.MENOSTAT
    X["pr_neg"] = flag(m.RECSTATUS2 == 0, m.RECSTATUS2.notna())
    X["rec1"], X["rec3"] = m.RECSTATUS1, m.RECSTATUS3
    grade = m.HISTGRAD.where(m.HISTGRAD.between(1, 4))
    X["grade"], X["grade_high"] = grade, flag(grade >= 3, grade.notna())
    X["grade_low"] = flag(grade == 1, grade.notna())
    X["high_grade_pr_neg"] = flag((grade >= 3) & (m.RECSTATUS2 == 0))
    for i in range(1, 4):
        X[f"therapy{i}"] = m[f"THERAPY{i}"]
    X["dose_action1"], X["dose_action2"] = flag(m.AEACNRIB == 1), flag(m.AEACNRIB == 2)

    # Where the disease is
    X["meta"], X["loc"] = m.META, m.LOC
    sites = m[[f"METALOC{i}" for i in range(1, 7)]]
    for i in range(1, 7):
        X[f"site{i}"] = m[f"METALOC{i}"]
    X["n_sites"] = sites.sum(axis=1)
    X["only_site2"] = flag((m.METALOC2 == 1) & (X.n_sites == 1))
    X["n_visceral"] = m[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1)

    # Relapsed disease versus metastatic at first diagnosis, and how fast it relapsed
    stage, dx = m.STAGEINIT, m.STAGEINITDAY
    relapsed = (stage < 8) & stage.notna()
    X["stage_init"], X["de_novo"] = stage, flag(stage == 8, stage.notna())
    X["stage3"], X["relapsed"] = flag(stage.between(5, 7), stage.notna()), flag(relapsed)
    X["log_dx"] = np.log1p((-dx).clip(lower=0))
    X["log_dx_relapsed"] = X.log_dx.where(relapsed)
    X["dx_recency_1y"] = _recency(dx.where(relapsed), 1)
    X["dx_recency_3y"] = _recency(dx.where(relapsed), 3)
    X["relapse_within_5y"] = flag(relapsed & (dx > -1826))

    # Earlier drug treatment
    pm = tables["PriorMED"]
    g = pm.groupby("USUBJID")

    def count(df, mask=None):
        d = df if mask is None else df[mask]
        return d.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float)

    X["pm_n"] = count(pm).clip(upper=6)
    X["pm_any"] = flag(X.pm_n > 0)
    X["pm_progressed"] = count(pm, pm.PTMEDREAS == 1).clip(upper=3)
    X["pm_resp_pd"] = count(pm, pm.PTMEDBRESP == 4).clip(upper=3)
    start = g.PTMEDSTARTDAY.max().reindex(ids)
    end, first = g.PTMEDENDDAY.max().reindex(ids), g.PTMEDSTARTDAY.min().reindex(ids)
    for tau in (1, 2, 5):
        X[f"pm_start_recency_{tau}y"] = _recency(start, tau)
    for tau in (1, 3):
        X[f"pm_end_recency_{tau}y"] = _recency(end, tau)
    X["pm_log_start"] = np.log1p((-start).clip(lower=0))
    X["pm_log_end"] = np.log1p((-end).clip(lower=0))
    span = (-dx).clip(lower=30)
    X["pm_start_over_dx"], X["pm_end_over_dx"] = -start / span, -end / span
    X["pm_resistant"] = flag((X.pm_progressed > 0) | (end >= -365))
    X["pm_early_adjuvant"] = flag((count(pm, pm.PTMEDSET == 1) > 0) & (first >= -730))
    X["pm_unfinished"] = flag(count(pm, pm.PTMEDENDDAY.isna() | (pm.PTMEDENDDAY > 0)) > 0)
    for s in (1, 2, 3):
        d = pm[pm.PTMEDSET == s].groupby("USUBJID").PTMEDSTARTDAY.max().reindex(ids)
        X[f"pm_set{s}_recency"] = _recency(d, 2)
    for k in (2, 5):
        d = pm[pm.PTMEDNAM == k].groupby("USUBJID").PTMEDSTARTDAY.max().reindex(ids)
        X[f"pm_class{k}_recency"] = _recency(d, 2)

    # Earlier radiotherapy and surgery
    rad = tables["PriorRAD"].groupby("USUBJID").RADIOSTARTDAY.max().reindex(ids)
    sur = tables["PriorSUR"].groupby("USUBJID").SURGERYDAY.max().reindex(ids)
    X["rad_n"] = count(tables["PriorRAD"]).clip(upper=4)
    X["rad_recency"], X["sur_recency"] = _recency(rad, 2), _recency(sur, 2)
    X["rad_log"] = np.log1p((-rad).clip(lower=0))
    X["sur_log"] = np.log1p((-sur).clip(lower=0))
    recent = X[["pm_start_recency_2y", "pm_end_recency_1y", "rad_recency", "sur_recency"]]
    X["any_recency_max"] = recent.max(axis=1)
    X["any_recency_mean"] = recent.assign(dx=X.dx_recency_3y).mean(axis=1)

    # Current condition
    mean, high, last, chg = _window(tables["ECOG"], "ECOGDAY", "ECOG", ids)
    X["ecog_mean"], X["ecog_max"], X["ecog_last"], X["ecog_chg"] = mean, high, last, chg
    qol = {}
    for table, cols in (("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])):
        for c in cols:
            qol[c] = _window(tables[table], "QSDAY", c, ids)[0]
            X[f"qol_{c.lower()}"] = qol[c]
    X["qol_reserve"] = (qol["SCORE1"] + qol["SCORE2"] + qol["SCORE5"]
                        - qol["SCORE3"] - qol["SCORE4"]) / 5
    vs = tables["VS"]
    vs = vs[vs.WEIGHT.between(30, 200)]
    w_mean, _, _, w_chg = _window(vs, "VSTESTDAY", "WEIGHT", ids)
    X["weight_pct"] = 100 * w_chg / w_mean

    # Site 4 is the strongest single predictor, so let its effect vary
    site4, frail = m.METALOC4, last.fillna(0.5) + 0.5
    X["site4_grade"] = site4 * grade.fillna(2)
    X["site4_multi"] = flag((site4 == 1) & (X.n_sites >= 2))
    X["site4_relapsed"] = flag((site4 == 1) & relapsed)
    X["site4_pr_neg"] = site4 * (m.RECSTATUS2 == 0)
    X["site4_young"] = site4 * X.age_young
    X["site4_ecog"] = site4 * frail
    X["site4_recency"] = site4 * X.pm_start_recency_2y
    X["high_grade_recency"] = flag(grade >= 3) * X.pm_start_recency_2y
    X["fulv_prior"] = m.THERAPY1 * X.pm_any
    X["fulv_recency"] = m.THERAPY1 * X.pm_end_recency_1y
    return X.astype(float)
