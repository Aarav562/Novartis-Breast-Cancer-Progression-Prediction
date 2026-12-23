"""The public seven-model blend that scored 0.72, reused under the Apache License 2.0.

This file is third-party code, not ours. Licence text: LICENSES/Apache-2.0.txt.

Source: "Breasts and Hope" by prvsiyan, as packaged in "How to Hit 0.72 Verified" by
dosssi4nzk. It re-implements "Novartis BC V13 Peak 072" by caoyupeng, whose parts come from
kalidenaiarys (wide panel), Roman M (clinical Cox trio), AlekseiProvorov (day 100),
caoyupeng (probit ensemble, interval hazard), Malyshev Danil (domain pair) and
goodpjw2008 (compact models). All are public Kaggle notebooks under Apache 2.0.

Changes made here: kept only what PublicBlend needs, removed the module-level data loading,
made SurvivalPFN optional (about 7% of the trial weight; it needs an extra dataset), and made
the interval hazard's number of folds a constant so validation can use fewer.
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, rankdata
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import SplineTransformer

ID, YEAR = "USUBJID", 365.25
HAZARD_BAGS = (5, 5)  # folds, repeats

VISIT_TABLES = {"VS": ("v_", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT BMI"), "ECOG": ("e_", "ECOGDAY", "ECOG"),
                "ECG": ("g_", "ECGDAY", "QTCFTIME QTINTERV RRINTERV EGHEARTRAT QTINTERCAT"),
                "QS1": ("q_", "QSDAY", "SCORE1 SCORE2 SCORE3"), "QS2": ("q_", "QSDAY", "SCORE4 SCORE5")}   # prefix, day column, values

PRIOR_TABLES = ("PriorMED", "PriorRAD", "PriorSUR")

class PairEngine:
    """Harrell's C for many risk vectors on one set of patients.

    Finding the comparable pairs is the slow part and does not depend on the risk, so it happens once, here: patient i is
    comparable with j when i progressed and j was still at risk afterwards (later time, or the same day and censored).
    A score is then two comparisons over flat index arrays. Higher risk means earlier progression; ties count one half."""
    def __init__(self, T, E):
        T, E = np.asarray(T, float), np.asarray(E, bool)
        first = np.flatnonzero(E); later = T[first][:, None] < T; same = (T[first][:, None] == T) & ~E
        row, self.j = np.nonzero(later | same); self.i = first[row]
    def __call__(self, risk):
        risk = np.asarray(risk, float); a, b = risk[self.i], risk[self.j]
        return float((np.count_nonzero(a > b) + 0.5 * np.count_nonzero(a == b)) / len(a)) if len(a) else 0.5

def cindex(T, E, risk): return PairEngine(T, E)(risk)

TOTALS = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]          # adverse events, history entries and medications per patient

SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")

yes = lambda condition: condition.astype(float)

tally = lambda table, condition: condition.groupby(table[ID]).sum()      # how many of a patient's rows meet the condition

def patient_block(b):
    """One row per patient already: rename, recode, count sites."""
    site = {k: b[f"METALOC{k}"] for k in range(1, 7)}; known_day = b.STAGEINITDAY
    cols = dict(p_age=b.AGEGROUP, p_meno=b.MENOSTAT, p_eth_cauc=yes(b.ETHNIC == 1), p_stageinit=b.STAGEINIT,
                p_denovo=yes(b.STAGEINIT == 8).where(b.STAGEINIT.notna()), p_stagebsl=b.STAGEBSL, p_dx_days=-known_day,
                p_logdx=np.log1p((-known_day).clip(lower=0)), p_meta=b.META, p_loc=b.LOC)
    cols.update({f"p_metaloc{k}": v for k, v in site.items()}); cols["p_nmeta"] = pd.DataFrame(site).sum(axis=1, min_count=1)
    cols.update({f"p_rec{k}": b[f"RECSTATUS{k}"] for k in (1, 2, 3)}); cols["p_grade"] = b.HISTGRAD.mask(b.HISTGRAD == 99)
    cols.update({f"p_ae_rib{k}": yes(b.AEACNRIB == k) for k in (1, 2)}); cols.update({f"p_ther{k}": b[f"THERAPY{k}"] for k in range(1, 6)})
    return pd.concat([pd.DataFrame(cols), b[TOTALS], b[[c for c in b if c.startswith(SPARSE)]].fillna(0)], axis=1)

def trajectory(table, day, value, name):
    """Nine numbers for one measurement: first, last, min, max, mean, slope per 30 days, baseline (the reading nearest to day 0,
    up to day 14), late (the last reading from day 56 on) and late minus baseline. Slopes are closed-form sums, so no patient loop."""
    d = table[[ID, day, value]].dropna().sort_values([ID, day])
    if d.empty: return None
    x, y = d[day].astype(float), d[value].astype(float); by = d.groupby(ID)[value]
    n, sx, sy, sxx, sxy = (z.groupby(d[ID]).sum() for z in (x * 0 + 1, x, y, x * x, x * y)); spread = n * sxx - sx ** 2
    out = by.agg(["first", "last", "min", "max", "mean"]); out["slope"] = (n * sxy - sx * sy) / spread.where(spread > 1e-9) * 30.0
    distance = d[day].abs() + 1000 * (d[day] > 0)                # a reading before day 0 always beats one after it
    near = d.assign(distance=distance)[d[day] <= 14].sort_values([ID, "distance"], kind="stable")
    out["base"] = near.groupby(ID)[value].first(); out["late"] = d[d[day] >= 56].groupby(ID)[value].last(); out["dlate"] = out.late - out.base
    return out.add_prefix(name)

def visit_block(tabs, ids):
    """Trajectories of vitals, ECOG, ECG and quality of life, plus how many rows and how many distinct days each table has."""
    F = pd.DataFrame(index=ids); tabs = dict(tabs); vs = tabs["VS"]
    if len(vs): tabs["VS"] = vs.assign(BMI=vs.WEIGHT / (vs[ID].map(vs.groupby(ID).HEIGHT.median()) / 100.0) ** 2, WEIGHT=vs.WEIGHT.astype(float))
    if len(tabs["ECG"]): tabs["ECG"] = tabs["ECG"].assign(QTCFTIME=tabs["ECG"].QTCFTIME.clip(300, 650))
    for name, (prefix, day, values) in VISIT_TABLES.items():
        t = tabs[name]
        if not len(t): continue
        parts = [trajectory(t, day, v, f"{prefix}{v}_") for v in values.split() if v in t]; by = t.groupby(ID)[day]
        F = F.join([p for p in parts if p is not None]); F[f"n_{name}"] = t.groupby(ID).size(); F[f"n_{name}_days"] = by.nunique()
        F[[f"n_{name}", f"n_{name}_days"]] = F[[f"n_{name}", f"n_{name}_days"]].fillna(0)
    for name in VISIT_TABLES: F[f"n_{name}"] = F.get(f"n_{name}", 0.0)
    if "v_WEIGHT_base" in F:
        F["v_wpct"] = 100 * (F.v_WEIGHT_late - F.v_WEIGHT_base) / F.v_WEIGHT_base
        F["v_wpct_last"] = 100 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first
    if "e_ECOG_max" in F: F["e_worse"] = yes(F.e_ECOG_last > F.e_ECOG_first).where(F.e_ECOG_last.notna())
    return F

def prior_block(med, rad, sur, ids):
    """Therapy before the study: drug classes, settings, responses, and how long ago things started and ended (in days, positive)."""
    c = {}                                                      # counts: a patient without rows has zero of them
    d = {}                                                      # dates and bests: a patient without rows has none
    order = []
    def count(name, s): c[name] = s; order.append(name)
    def value(name, s): d[name] = s; order.append(name)
    if len(med):
        g, start, end = med.groupby(ID), med.PTMEDSTARTDAY, med.PTMEDENDDAY
        count("m_n", g.size()); value("m_nclass", g.PTMEDNAM.nunique())
        for k in range(1, 7): count(f"m_cls{k}", tally(med, med.PTMEDNAM == k))
        for k in (1, 2, 3): count(f"m_set{k}", tally(med, med.PTMEDSET == k))
        count("m_reas_prog", tally(med, med.PTMEDREAS == 1)); count("m_resp_pd", tally(med, med.PTMEDBRESP == 4)); value("m_resp_best", g.PTMEDBRESP.min())
        value("m_last_end", -g.PTMEDENDDAY.max()); value("m_first_start", -g.PTMEDSTARTDAY.min()); value("m_last_start", -g.PTMEDSTARTDAY.max())
        count("m_ongoing", tally(med, end.isna() | (end > 0))); count("m_recent_met", tally(med, (med.PTMEDSET == 3) & (start > -730)))
    if len(rad):
        g = rad.groupby(ID); count("r_n", g.size()); value("r_last_end", -g.RADIOENDDAY.max()); value("r_first_start", -g.RADIOSTARTDAY.min())
        for k in range(1, 7): count(f"r_loc{k}", tally(rad, rad.RADIOLOC == k))
        for k in (1, 2, 3): count(f"r_set{k}", tally(rad, rad.RADIOSET == k))
    if len(sur):
        g = sur.groupby(ID); count("s_n", g.size()); value("s_last", -g.SURGERYDAY.max()); value("s_first", -g.SURGERYDAY.min())
        count("s_resid", tally(sur, sur.SURGERYRESIDIS == 1)); count("s_resid_unk", tally(sur, sur.SURGERYRESIDIS == 99))
    both = {k: (c[k].reindex(ids).fillna(0) if k in c else d[k].reindex(ids)) for k in order}
    return pd.DataFrame(both, index=ids)

def composites(F, med):
    """Second-generation features: what oncologists derive from the same tables. Classes 1 to 4 are long regimens (median three to four
    years, endocrine-like), classes 5 and 6 short ones (median three months, chemotherapy-like)."""
    if len(med):
        endo, chemo = med[med.PTMEDNAM.between(1, 4)], med[med.PTMEDNAM.between(5, 6)]; size = lambda t: t.groupby(ID).size().reindex(F.index).fillna(0)
        F["m_et_n"], F["m_ch_n"], F["m_et_last_end"] = size(endo), size(chemo), -endo.groupby(ID).PTMEDENDDAY.max().reindex(F.index)
        F["m_et_resist"] = yes(F.m_et_last_end < 365)
        F["m_et_years"] = ((endo.PTMEDENDDAY.fillna(0) - endo.PTMEDSTARTDAY) / YEAR).groupby(endo[ID]).sum().reindex(F.index).fillna(0)
        adjuvant = endo[endo.PTMEDSET.isin([1, 2])]                              # a masked end day means: still on it after day 0
        F["m_adj_et_gap"] = -adjuvant.PTMEDENDDAY.fillna(1.0).groupby(adjuvant[ID]).max().reindex(F.index)
        F["m_relapse12_adj"], F["m_adv_et"], F["m_adv_ch"] = yes(F.m_adj_et_gap < 365), size(endo[endo.PTMEDSET == 3]), size(chemo[chemo.PTMEDSET == 3])
        F["m_line2"] = yes((F.m_relapse12_adj == 1) | (F.m_adv_et > 0)); F["p_fulv_line2"] = F.p_ther1 * F.m_line2
    soft = F[[f"p_metaloc{k}" for k in (1, 3, 4, 5, 6)]].fillna(0).sum(axis=1)
    F["p_dfi_y"], F["p_recent_dx"] = (F.p_dx_days / YEAR).mask(F.p_denovo == 1, 0), yes(F.p_dx_days < 180)
    F["p_late_relapse"] = yes((F.p_denovo == 0) & (F.p_dx_days > 5 * YEAR)); F["p_bone_only"], F["p_nonbone_n"] = yes((F.p_metaloc2 == 1) & (soft == 0)), soft
    return F

def build_features(base, tabs, full=True):
    """Patient table and long tables in, one float row per patient out. full=False stops before the composites (the first version's table).
    Prefixes name the source: p_ patient, v_ e_ g_ q_ visits, m_ r_ s_ prior therapy, n_ visit counts."""
    b = base.set_index(ID); med, rad, sur = (tabs[t] for t in PRIOR_TABLES)
    F = pd.concat([patient_block(b), visit_block(tabs, b.index), prior_block(med, rad, sur, b.index)], axis=1)
    F["n_prior_any"] = sum(F.get(c, 0) for c in ("m_n", "r_n", "s_n"))
    F["p_hist_days"] = F[[c for c in ("p_dx_days", "m_first_start", "r_first_start", "s_first") if c in F]].max(axis=1)
    return (composites(F, med) if full else F).astype(float)

def usable_columns(F, least=10):
    """Columns in which at least `least` patients differ from the most common value (blank counts as zero)."""
    return [c for c in F if F[c].nunique() > 1 and len(F) - F[c].fillna(0).value_counts().iloc[0] >= least]

GROUPS = {"schedule": ("n_",), "sparse": SPARSE, "long": ("v_", "e_", "g_", "q_"), "prior": ("m_", "r_", "s_"), "patient": ("p_",)}

def feature_groups(cols): return {g: [c for c in cols if c.startswith(prefixes)] for g, prefixes in GROUPS.items()}

SLIM = ["e_ECOG_base", "e_ECOG_max", "e_ECOG_late", "e_worse", "v_wpct", *[f"v_{x}_base" for x in ("BMI", "WEIGHT", "HRTRATE", "SYSBP")],
        *[f"g_QTCFTIME_{x}" for x in ("base", "max", "dlate")], *[f"q_SCORE{k}_base" for k in range(1, 6)], *[f"q_SCORE{k}_dlate" for k in (1, 2, 3)]]

def feature_sets(cols):
    """Column menus. CORE drops visit counts and sparse blocks, NOSCHED only the counts. PP is patient + prior therapy; PPR adds the four
    totals, PPRS a slim set of visit values. TRIAL is PP + slim without maxima, because more visits give larger maxima."""
    G = feature_groups(cols); drop = set(G["schedule"]); slim = [c for c in SLIM if c in cols]; pp = G["patient"] + G["prior"]; ppr = pp + [c for c in TOTALS if c in cols]
    return dict(CORE=[c for c in cols if c not in drop | set(G["sparse"])], NOSCHED=[c for c in cols if c not in drop], PP=pp, PPR=ppr, PPRS=ppr + slim,
                TRIAL=pp + [c for c in slim if not c.endswith("_max")])

def make_folds(T, E, k=5, repeats=5, seed=0):
    """[(repeat, train rows, validation rows)]: k folds, stratified on event and follow-up quartile, reshuffled per repeat."""
    T, E = np.asarray(T), np.asarray(E); layer = 4 * E + np.digitize(T, np.quantile(T, [.25, .5, .75])); plan = []
    for r in range(repeats):
        rng, part = np.random.default_rng(seed + r), np.zeros(len(T), int)
        for s in np.unique(layer):
            rows = rng.permutation(np.flatnonzero(layer == s)); part[rows] = (np.arange(len(rows)) + rng.integers(k)) % k
        plan += [(r, np.flatnonzero(part != f), np.flatnonzero(part == f)) for f in range(k)]
    return plan

class Ranker:
    """Every model here: fit(X, T, E), then predict(X) gives a risk (higher = earlier progression). Subclasses write learn and risk."""
    cols = None
    def pick(self, X): return X[self.cols] if self.cols else X
    def fit(self, X, T, E): self.learn(self.pick(X), np.asarray(T, float), np.asarray(E, float)); return self
    def predict(self, X): return self.risk(self.pick(X))

class Scaler:
    """Median fill, optional clip to the 1st and 99th percentile, a flag for each column with over 5% blanks, unit variance."""
    def __init__(self, X, clip=True):
        X = X.astype(float); blank = X.isna().mean(); self.med, self.flags = X.median(), list(blank.index[blank > .05])
        self.band = (X.quantile(.01), X.quantile(.99)) if clip else None
        Z = self.fill(X); self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
    def fill(self, X):
        Z = X.fillna(self.med); Z = Z.clip(*self.band, axis=1) if self.band else Z
        return Z.join(X[self.flags].isna().astype(float).add_prefix("isna_"))
    def __call__(self, X): return ((self.fill(X.astype(float)) - self.mu) / self.sd).fillna(0).values

class CoxRidge(Ranker):
    """Ridge Cox regression, Breslow ties. With rows sorted by falling time a risk set is a prefix, so one cumulative sum gives every
    denominator, and a second one, run backwards, gives the gradient without ever building the n x p matrix of risk-set means."""
    def __init__(self, l2=0.05, cols=None): self.l2, self.cols = l2, cols
    def learn(self, X, T, E):
        from scipy.optimize import minimize
        self.scale = Scaler(X); o = np.argsort(-T, kind="stable"); Z, t, e = self.scale(X)[o], T[o], E[o]; n = len(t); end = np.searchsorted(-t, -t, "right") - 1
        def loss(beta):
            eta = Z @ beta; eta -= eta.max(); w = np.exp(eta); at_risk = np.cumsum(w)[end]
            pull = np.cumsum(np.bincount(end, e / at_risk, n)[::-1])[::-1]        # for each patient: the sum of 1 / at_risk over the events it was at risk for
            return (e @ (np.log(at_risk) - eta)) / n + .5 * self.l2 * beta @ beta, Z.T @ (w * pull - e) / n + self.l2 * beta
        self.beta = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x
    def risk(self, X): return self.scale(X) @ self.beta

def martingale_target(T, E):
    """Events minus expected events at each patient's time (Nelson-Aalen). Large = progressed early. Turns any regressor into a survival ranker."""
    _, at, size = np.unique(np.asarray(T, float), return_inverse=True, return_counts=True); E = np.asarray(E, float)
    still = len(E) - np.cumsum(size) + size
    return E - np.cumsum(np.bincount(at, E) / still)[at]

class Boosted(Ranker):
    """XGBoost with a survival loss; blanks are handled by the trees. Subclasses say how time and event become a label."""
    base = dict(eta=.02, max_depth=2, subsample=.8, colsample_bynode=.5, min_child_weight=5, reg_lambda=5.0, nthread=2, verbosity=0)
    sign = 1
    def __init__(self, cols=None, rounds=400, **params): self.cols, self.rounds, self.params = cols, rounds, self.base | params
    def learn(self, X, T, E):
        import xgboost as xgb
        self.m = xgb.train(self.params, self.label(xgb.DMatrix(X.values), T, E), self.rounds)
    def risk(self, X):
        import xgboost as xgb
        return self.sign * self.m.predict(xgb.DMatrix(X.values), output_margin=True)

class XGBCox(Boosted):
    base = dict(objective="survival:cox") | Boosted.base
    def label(self, d, T, E): d.set_label(np.where(E == 1, T, -T)); return d          # a negative time marks a censored patient

class ETMart(Ranker):
    """Extra trees on the martingale residual."""
    def __init__(self, cols=None, n=500, leaf=20, mf=0.3, seed=0): self.cols, self.kw = cols, dict(n_estimators=n, min_samples_leaf=leaf, max_features=mf, random_state=seed, n_jobs=2)
    def learn(self, X, T, E):
        from sklearn.ensemble import ExtraTreesRegressor
        self.scale = Scaler(X, clip=False); self.m = ExtraTreesRegressor(**self.kw).fit(self.scale(X), martingale_target(T, E))
    def risk(self, X): return self.m.predict(self.scale(X))

def rank01(risk): return rankdata(np.asarray(risk, float)) / max(len(risk), 1)          # average ranks in (0, 1]; the metric sees nothing else

class RankEnsemble:
    """A committee that votes with ranks, so log hazards, residuals and times need no common scale. members: list of factories."""
    def __init__(self, members, weights=None): self.members, self.w = members, np.ones(len(members)) if weights is None else np.asarray(weights, float)
    def fit(self, X, T, E): self.fitted = [make().fit(X, T, E) for make in self.members]; return self
    def predict_members(self, X): return np.column_stack([rank01(m.predict(X)) for m in self.fitted])
    def predict(self, X): return self.predict_members(X) @ (self.w / self.w.sum())

class ForkClinical:
    """v1 ensemble + a bag of four boosted Cox models + extra trees (the domain blend), then 22% weight on a
    depth-2 boosted Cox model that sees only clinical columns (patient, prior therapy, ECOG, quality of life)."""
    def __init__(self, core, nosched, nthread=2):
        self.core, self.nosched, self.nt = core, nosched, nthread
        self.clinical = [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]
    def fit(self, X, T, E):
        core, nos, nt = self.core, self.nosched, self.nt
        self.base = RankEnsemble([lambda: CoxRidge(l2=1.0, cols=core), lambda: XGBCox(cols=nos, nthread=nt),
                                  lambda: ETMart(cols=core)]).fit(X, T, E)
        self.boost = [XGBCox(cols=c, seed=sd, max_depth=d, rounds=r, min_child_weight=8, reg_lambda=8.0, nthread=nt).fit(X, T, E)
                      for c, sd, d, r in [(core, 31, 2, 340), (nos, 47, 2, 400), (nos, 89, 3, 245), (core, 97, 1, 540)]]
        self.trees = ETMart(cols=core, n=450, leaf=12, mf=0.18, seed=73).fit(X, T, E)
        self.small = XGBCox(cols=self.clinical, seed=57, rounds=300, max_depth=2, nthread=nt).fit(X, T, E)
        return self
    def old(self, X):
        ridge, xgb0, et0 = self.base.predict_members(X).T
        bag = np.mean([rank01(m.predict(X)) for m in self.boost], axis=0)
        dom = 0.23 * ridge + 0.47 * (0.25 * xgb0 + 0.75 * bag) + 0.30 * (0.55 * et0 + 0.45 * rank01(self.trees.predict(X)))
        return 0.65 * self.base.predict(X) + 0.35 * dom
    def predict(self, X):
        return 0.78 * self.old(X) + 0.22 * rank01(self.small.predict(X))

PROBIT_COLUMNS = """
p_age p_age_young p_age_elderly p_age_1 p_age_2 p_age_3 p_age_4 p_age_5 p_meno p_age_x_meno p_stageinit p_st_1_2 p_st_3 p_denovo p_stagebsl p_logdx p_log_hist_days p_recurrent p_recurrent_logdx p_recency_rec_dx_1095
p_recency_rec_dx_365 p_rec_short_dfi_5y p_meta p_non_meta p_loc p_metaloc1 p_metaloc2 p_metaloc3 p_metaloc4 p_metaloc5 p_metaloc6 p_nmeta p_liver_or_brain p_visceral_cnt p_bone_only p_liver_x_grade p_liver_and_multi
p_liver_non_denovo p_liver_x_pr_neg p_liver_x_young p_liver_x_ecog p_rec1 p_rec2 p_rec3 p_pr_neg p_er_or_pr_neg p_grade p_high_grade p_grade1 p_high_grade_x_pr_neg p_high_grade_x_pm_rec p_ther1 p_ther2 p_ther3 p_ae_rib1
p_ae_rib2 m_n m_has m_reas_prog m_resp_pd m_endo_res m_endo_primary_res m_ongoing m_recency_start_365 m_recency_start_730 m_recency_start_1825 m_recency_end_365 m_recency_end_1095 m_last_start_over_dx m_last_end_over_dx
m_total_dur m_log_last_start m_log_last_end r_log_last_start r_log_last_end s_log_last m_cls5_recency m_cls2_recency m_cls2 m_set1_recency m_set2_recency m_set2 m_set3_recency m_set3 r_n r_recency_start_730 r_set1_recency
s_n s_recency_730 p_prior_max_recency p_prior_mean_recency p_prior_any_x_rec p_fulv_x_pm p_fulv_x_pm_rec p_liver_x_pm_rec v_PULSE_PRESSURE_mean v_PULSE_PRESSURE_last v_PULSE_PRESSURE_max v_MEAN_AP_mean v_PP_RATIO_mean
v_SHOCK_INDEX_mean v_SHOCK_INDEX_max v_FUSED_SHOCK_mean v_FUSED_SHOCK_last v_SYSBP_mean v_SYSBP_last v_DIABP_mean v_HRTRATE_mean v_FUSED_HR_mean v_FUSED_HR_max v_FUSED_HR_slope v_WEIGHT_last v_BMI_mean v_BSA_mean
v_wpct_last v_wpct_late v_wloss_ge3 p_ecog_x_shock p_pp_over_age g_QTCF_R_mean g_QTCF_R_last g_QTCF_R_delta g_QTINTERV_delta g_RR_R_mean g_EGHEARTRAT_delta g_qtcf_ge450 e_ECOG_first e_ECOG_last e_ECOG_mean e_ECOG_max
e_ECOG_slope e_ECOG_delta e_ECOG_dlate e_worse e_ever_ge1 e_ever_ge2 q_SCORE1_first q_SCORE1_mean q_SCORE2_first q_SCORE2_mean q_SCORE2_last q_SCORE3_mean q_SCORE4_mean q_SCORE5_first q_SCORE5_mean q_QS1_NET_first
q_QS1_NET_mean q_QS2_NET_first q_QS2_NET_mean q_GLOBAL_RESERVE_mean q_GLOBAL_RESERVE_first q_GLOBAL_RESERVE_last q_GLOBAL_RESERVE_delta q_ecog_x_symp q_ecog_x_res""".split()

def probit_table(base, tabs):
    """One row per patient: therapy fades with time, the liver gets products, and each visit table adds a few physiological ratios."""
    b, A = base.set_index(ID), build_features(base, tabs).copy(); blank = pd.Series(np.nan, index=A.index)
    a = lambda c: A[c] if c in A else blank
    n = lambda c: a(c).fillna(0)                                                              # counts: nothing recorded means zero
    known = lambda flag, source: yes(flag).where(source.notna())
    fade = lambda days, tau: (1 / (1 + days.clip(lower=0) / tau)).fillna(0)
    log = lambda days: np.log1p(days.clip(lower=0))
    for c in ("m_n", "m_reas_prog", "m_resp_pd", "m_ongoing", "m_cls2", "m_set2", "m_set3", "r_n", "s_n"): A[c] = n(c)
    med, rad, sur = (tabs[t] for t in PRIOR_TABLES); vs, ecg, qs1, qs2 = (tabs[t] for t in ("VS", "ECG", "QS1", "QS2"))
    since = lambda t, day, rows=None: (-(t if rows is None else t[rows]).groupby(ID)[day].max()).reindex(A.index) if len(t) else blank
    # patient
    age, stage, dx, liver, grade, pr, nmeta = b.AGEGROUP, b.STAGEINIT, a("p_dx_days"), b.METALOC4, a("p_grade"), b.RECSTATUS2, a("p_nmeta")
    back, young, prneg, high = stage < 8, age <= 2, pr == 0, grade >= 3
    A["p_age_young"], A["p_age_elderly"], A["p_age_x_meno"] = yes(young), yes(age >= 4), age * b.MENOSTAT
    for k in range(1, 6): A[f"p_age_{k}"] = yes(age == k)
    A["p_st_1_2"], A["p_st_3"], A["p_log_hist_days"] = known(stage.between(1, 4), stage), known(stage.between(5, 7), stage), log(a("p_hist_days"))
    A["p_recurrent"], A["p_recurrent_logdx"], A["p_rec_short_dfi_5y"] = yes(back), log(dx.where(back)), yes(back & (dx < 1825))
    for tau in (1095, 365): A[f"p_recency_rec_dx_{tau}"] = fade(dx.fillna(1e6), tau).where(back, 0)
    A["p_non_meta"], A["p_liver_or_brain"], A["p_visceral_cnt"] = yes(b.META == 0), yes((liver == 1) | (b.METALOC3 == 1)), b[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1)
    A["p_bone_only"], A["p_liver_and_multi"], A["p_liver_non_denovo"] = yes((b.METALOC2 == 1) & (nmeta == 1)), yes((liver == 1) & (nmeta >= 2)), yes((liver == 1) & back)
    A["p_pr_neg"], A["p_er_or_pr_neg"], A["p_high_grade"], A["p_grade1"] = known(prneg, pr), yes(prneg | (b.RECSTATUS3 == 0)), known(high, grade), known(grade == 1, grade)
    # prior therapy
    start, end, first = a("m_last_start"), a("m_last_end"), a("m_first_start"); rad_start = since(rad, "RADIOSTARTDAY")
    A["m_has"], A["m_endo_res"] = yes(n("m_n") > 0), yes((n("m_reas_prog") > 0) | ((n("m_n") > 0) & (end <= 365)))
    A["m_endo_primary_res"], A["m_total_dur"] = yes((n("m_set1") > 0) & (first <= 730)), (med.PTMEDENDDAY - med.PTMEDSTARTDAY).clip(lower=0).groupby(med[ID]).sum().reindex(A.index).fillna(0) if len(med) else 0.0
    for tau in (365, 730, 1825): A[f"m_recency_start_{tau}"] = fade(start, tau)
    for tau in (365, 1095): A[f"m_recency_end_{tau}"] = fade(end, tau)
    for name, days in dict(m_log_last_start=start, m_log_last_end=end, r_log_last_start=rad_start, r_log_last_end=a("r_last_end"), s_log_last=a("s_last")).items(): A[name] = log(days)
    for name, value in (("last_start", start), ("last_end", end)): A[f"m_{name}_over_dx"] = value / dx.clip(lower=30)
    for k in (2, 5): A[f"m_cls{k}_recency"] = fade(since(med, "PTMEDSTARTDAY", med.PTMEDNAM == k) if len(med) else blank, 730)
    for k in (1, 2, 3): A[f"m_set{k}_recency"] = fade(since(med, "PTMEDSTARTDAY", med.PTMEDSET == k) if len(med) else blank, 730)
    A["r_recency_start_730"], A["s_recency_730"] = fade(rad_start, 730), fade(a("s_last"), 730)
    A["r_set1_recency"] = fade(since(rad, "RADIOSTARTDAY", rad.RADIOSET == 1) if len(rad) else blank, 730)
    latest = A[["m_recency_start_730", "m_recency_end_365", "r_recency_start_730", "s_recency_730"]]
    A["p_prior_max_recency"], A["p_prior_mean_recency"] = latest.max(axis=1), pd.concat([latest, A.p_recency_rec_dx_1095], axis=1).mean(axis=1)
    A["p_prior_any_x_rec"] = np.log1p(n("m_n") + n("r_n") + n("s_n")) * A.p_prior_max_recency
    A["p_fulv_x_pm"], A["p_fulv_x_pm_rec"], A["p_high_grade_x_pm_rec"], A["p_high_grade_x_pr_neg"] = b.THERAPY1 * A.m_has, b.THERAPY1 * A.m_recency_end_365, yes(high) * A.m_recency_start_730, yes(high & prneg)
    # visits: ratios are formed visit by visit, then summarised. Heart rates from vitals and ECG are pooled
    def add(table, day, value, name):
        if len(table) and (t := trajectory(table, day, value, name + "_")) is not None:
            t[name + "_delta"] = (t[name + "_last"] - t[name + "_first"]).where(table.dropna(subset=[day, value]).groupby(ID).size() >= 2)
            for c in t: A[c] = t[c]
    if len(vs):
        height, sys_, gap = vs[ID].map(vs.groupby(ID).HEIGHT.median()), vs.SYSBP.replace(0, np.nan), vs.SYSBP - vs.DIABP
        vs = vs.assign(BSA=np.sqrt((height * vs.WEIGHT.astype(float)).clip(lower=0) / 3600.0), PULSE_PRESSURE=gap, MEAN_AP=vs.DIABP + gap / 3.0, SHOCK_INDEX=vs.HRTRATE / sys_, PP_RATIO=gap / sys_)
        for v in ("BSA", "PULSE_PRESSURE", "MEAN_AP", "SHOCK_INDEX", "PP_RATIO"): add(vs, "VSTESTDAY", v, "v_" + v)
    if len(ecg):
        rr, rate = ecg.RRINTERV, ecg.EGHEARTRAT.where(ecg.EGHEARTRAT > 0); cube = lambda sec: ecg.QTINTERV / np.power(sec, 1.0 / 3.0)
        ecg = ecg.assign(QTCF_R=ecg.QTCFTIME.fillna(cube((rr / 1000.0).where(rr > 0))).fillna(cube(60.0 / rate)).clip(300, 650), RR_R=rr.fillna(60000.0 / rate).clip(300, 1800))
        for v in ("QTCF_R", "QTINTERV", "RR_R", "EGHEARTRAT"): add(ecg, "ECGDAY", v, "g_" + v)
    pulse = [t[[ID, day, v]].set_axis([ID, "DAY", "HR"], axis=1).dropna() for t, day, v in ((vs, "VSTESTDAY", "HRTRATE"), (ecg, "ECGDAY", "EGHEARTRAT")) if len(t)]
    if pulse: add(pd.concat(pulse, ignore_index=True), "DAY", "HR", "v_FUSED_HR")
    if len(tabs["ECOG"]): add(tabs["ECOG"], "ECOGDAY", "ECOG", "e_ECOG")
    if len(qs1): add(qs1.assign(NET=qs1.SCORE2 - qs1.SCORE3), "QSDAY", "NET", "q_QS1_NET")
    if len(qs2): add(qs2.assign(NET=qs2.SCORE5 - qs2.SCORE4), "QSDAY", "NET", "q_QS2_NET")
    for s in ("mean", "last"): A[f"v_FUSED_SHOCK_{s}"] = a(f"v_FUSED_HR_{s}") / a(f"v_SYSBP_{s}").replace(0, np.nan)
    A["v_wpct_late"], A["v_wloss_ge3"], A["p_pp_over_age"] = a("v_wpct"), known(a("v_wpct_last") <= -3.0, a("v_wpct_last")), a("v_PULSE_PRESSURE_mean") / age.clip(lower=1.0)
    A["g_qtcf_ge450"], A["e_ever_ge1"], A["e_ever_ge2"] = known(a("g_QTCF_R_max") >= 450.0, a("g_QTCF_R_max")), known(a("e_ECOG_max") >= 1, a("e_ECOG_max")), known(a("e_ECOG_max") >= 2, a("e_ECOG_max"))
    score = lambda s: [a(f"q_SCORE{k}_{s}") for k in range(1, 6)]
    for s in ("mean", "first", "last"): q1, q2, q3, q4, q5 = score(s); A[f"q_GLOBAL_RESERVE_{s}"] = (q1 + q2 + q5 - q3 - q4) / 5.0
    q1, q2, q3, q4, q5 = score("mean"); frail = a("e_ECOG_last").fillna(.5) + .5 if "e_ECOG_last" in A else blank
    A["q_GLOBAL_RESERVE_delta"] = A.q_GLOBAL_RESERVE_last - A.q_GLOBAL_RESERVE_first
    A["q_ecog_x_symp"], A["q_ecog_x_res"], A["p_ecog_x_shock"] = frail * (.5 * (q3 + q4) / 100.0), frail * (1.0 - (q1 + q2 + q5) / 3.0 / 100.0), frail * A.v_FUSED_SHOCK_mean
    for name, other in dict(x_grade=grade.fillna(2.0), x_pr_neg=yes(prneg), x_young=yes(young), x_ecog=frail, x_pm_rec=A.m_recency_start_730).items(): A[f"p_liver_{name}"] = liver * other
    return A.reindex(columns=PROBIT_COLUMNS).astype(float)

class ProbitScale:
    """Median fill, clip to the 1st and 99th percentile, normal scores for columns with more than ten levels, standardise."""
    def __init__(self, X):
        self.median, self.low, self.high, self.levels = X.median(), X.quantile(.01), X.quantile(.99), {}
        Z = X.fillna(self.median).clip(self.low, self.high, axis=1)
        self.levels = {c: np.sort(Z[c].values) for c in Z if Z[c].nunique() > 10}; Z = self.gauss(Z); self.mean, self.sd = Z.mean(), Z.std().replace(0, 1.0).fillna(1.0)
    def gauss(self, Z):
        for c, v in self.levels.items(): Z[c] = norm.ppf(np.clip(((np.searchsorted(v, Z[c].values, side="left") + np.searchsorted(v, Z[c].values, side="right")) * .5 + .5) / (len(v) + 1.0), 1e-4, 1 - 1e-4))
        return Z
    def __call__(self, X): return np.ascontiguousarray(((self.gauss(X[self.median.index].fillna(self.median).clip(self.low, self.high, axis=1)) - self.mean) / self.sd).fillna(0.0).values)

class PairLoss:
    """Shared part of the rankers: who should come before whom. A model is whatever maps scaled rows to a risk."""
    def fit(self, X, T, E):
        self.scale = ProbitScale(X); before = (T[:, None] < T[None]) | ((T[:, None] == T[None]) & (E[None] == 0)); self.learn(self.scale(X), T, E, *np.where(before & (E[:, None] == 1))); return self
    def predict(self, X): return self.risk(self.scale(X))

class PolyPairs(PairLoss):
    """Kernel with squares and pairwise products, logistic pair loss. `gap` weighs a pair by how far apart the two times are."""
    def __init__(self, gap=0.0, l2=.015): self.gap, self.l2 = gap, l2
    def gram(self, A, B): line = (A @ B.T) / A.shape[1]; return line + .30 * (line * line)
    def learn(self, Z, T, E, i, j):
        weight = np.maximum(np.log(np.maximum(T[j], 1.0) / np.maximum(T[i], 1.0)), 1e-3) ** self.gap if self.gap > 0 else np.ones(len(i)); weight = torch.from_numpy(weight / weight.sum())
        self.Z = torch.from_numpy(Z); K = self.gram(self.Z, self.Z); i, j = torch.from_numpy(i), torch.from_numpy(j); a = torch.zeros(len(Z), dtype=torch.float64, requires_grad=True)
        search = torch.optim.LBFGS([a], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")
        def loss():
            search.zero_grad(); s = torch.clamp(K @ a, -30.0, 30.0); value = torch.sum(weight * torch.nn.functional.softplus(s[j] - s[i])) + .5 * self.l2 * torch.dot(a, s); value.backward(); return value
        search.step(loss); self.a = a.detach()
    def risk(self, Z): return (self.gram(torch.from_numpy(Z), self.Z) @ self.a).numpy()

class SplinePairs(PairLoss):
    """A ridge on every column plus smooth curves for sixteen of them."""
    CURVES = {"p_logdx", "m_recency_start_730", "m_recency_end_365", "m_last_start_over_dx", "v_PULSE_PRESSURE_mean", "v_SHOCK_INDEX_mean", "v_SYSBP_mean", "v_BMI_mean", "v_wpct_last", "g_QTINTERV_delta",
              "g_QTCF_R_mean", "g_EGHEARTRAT_delta", "q_GLOBAL_RESERVE_mean", "q_SCORE2_mean", "q_SCORE5_mean", "e_ECOG_mean"}
    def widen(self, Z): return np.ascontiguousarray(np.hstack([Z, .5 * ((self.curve.transform(Z[:, self.at]) - self.mean) / self.sd)]))
    def learn(self, Z, T, E, i, j):
        self.at = [k for k, c in enumerate(self.scale.median.index) if c in self.CURVES]; self.curve = SplineTransformer(n_knots=4, degree=2, include_bias=False).fit(Z[:, self.at])
        B = self.curve.transform(Z[:, self.at]); self.mean, self.sd = B.mean(axis=0), np.where(B.std(axis=0) > 1e-6, B.std(axis=0), 1.0); Z, n, m = self.widen(Z), len(T), len(i)
        def loss(w):
            s = np.clip(Z @ w, -30.0, 30.0); d = s[j] - s[i]; g = expit(d) / m
            return float(np.logaddexp(0.0, d).mean() + .5 * 2.0 * (w @ w)), Z.T @ (np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)) + 2.0 * w
        self.w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
    def risk(self, Z): return self.widen(Z) @ self.w

class SparsePairs(PairLoss):
    """Elastic net on the pair loss: 200 accelerated proximal steps."""
    def learn(self, Z, T, E, i, j, l1=.002, l2=3.0):
        n, p = Z.shape; w, y, k = np.zeros(p), np.zeros(p), 1.0; step = 1.0 / (l2 + .5 * (Z * Z).sum(axis=1).mean() + 1e-6)
        for _ in range(200):
            s = np.clip(Z @ y, -30.0, 30.0); g = expit(s[j] - s[i]) / len(i); z = y - step * (Z.T @ (np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)) + l2 * y)
            new = np.sign(z) * np.maximum(np.abs(z) - step * l1, 0.0); k_new = .5 * (1.0 + np.sqrt(1.0 + 4.0 * k * k)); y = new + ((k - 1.0) / k_new) * (new - w); w, k = new, k_new
        self.w = w
    def risk(self, Z): return Z @ self.w

class ProbitCox(PairLoss):
    """Ridge Cox regression on the same scaled columns."""
    def learn(self, Z, T, E, i, j, l2=1.5):
        o = np.argsort(-T, kind="stable"); Z, t, e, n = Z[o], T[o], E[o].astype(float), len(T); last = np.searchsorted(-t, -t, side="right") - 1; hit = e == 1
        def loss(beta):
            eta = np.clip(Z @ beta, -30.0, 30.0); eta -= eta.max(); w = np.exp(eta); S0 = np.cumsum(w)[last]; S1 = np.cumsum(w[:, None] * Z, axis=0)[last]
            return float(-np.sum(e * (eta - np.log(S0))) / n + .5 * l2 * (beta @ beta)), -(Z[hit].sum(0) - (S1[hit] / S0[hit, None]).sum(0)) / n + l2 * beta
        self.w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
    def risk(self, Z): return Z @ self.w

class ScaledTimes:
    """CatBoost failure-time models with four noise scales, one per seed."""
    def __init__(self, seeds): self.seeds = seeds
    def fit(self, X, T, E):
        from catboost import CatBoostRegressor
        label = np.column_stack([T, np.where(E == 1, T, -1.0)]); menu = [(.60, 30.0, 600), (.75, 35.0, 580), (.55, 35.0, 620), (.85, 30.0, 550)]
        self.models = [CatBoostRegressor(loss_function=f"SurvivalAft:dist=Normal;scale={sc}", iterations=it, depth=2, learning_rate=.02, l2_leaf_reg=l2, rsm=.35, subsample=.75, random_seed=seed, thread_count=4,
                                         verbose=False, allow_writing_files=False).fit(X.values, label) for seed, (sc, l2, it) in zip(self.seeds, menu * 3)]; return self
    def predict(self, X): return np.mean([-m.predict(X.values) for m in self.models], axis=0)

def probit(risk):
    """Ranks turned into normal scores; with four patients or fewer, centred ranks."""
    r = pd.Series(np.asarray(risk, float)).rank().values; return r / max(len(r), 1) - .5 if len(r) <= 4 else norm.ppf(np.clip((r - .5) / len(r), 1e-4, 1 - 1e-4))

class ProbitEnsemble:
    """caoyupeng's recipe: six rankers, each fitted on 25 folds and once on everybody, averaged as normal scores. repeats=0 skips the folds."""
    def __init__(self, repeats=5): self.repeats = repeats
    def members(self):
        return {"kernel": (.26, lambda s: PolyPairs()), "kernel, far pairs first": (.16, lambda s: PolyPairs(gap=.35)), "splines": (.10, lambda s: SplinePairs()), "elastic net": (.08, lambda s: SparsePairs()),
                "ridge Cox": (.10, lambda s: ProbitCox()), "CatBoost, failure time": (.30, lambda s: ScaledTimes([11 + s, 29 + s, 47 + s, 73 + s] if s is not None else [101 + 37 * k for k in range(12)]))}
    def fit(self, X, T, E):
        T, E, X = np.asarray(T, float), np.asarray(E, int), X[[c for c in PROBIT_COLUMNS if c in X]]; self.columns = [c for c in X if X[c].nunique() > 1 and (X[c].fillna(0) != X[c].fillna(0).mode().iloc[0]).sum() >= 10]; X = X[self.columns]
        folds = make_folds(T, E, 5, self.repeats, 2026); self.bags, self.full, self.oof = {}, {}, {}
        for name, (_, make) in self.members().items():
            self.bags[name], self.full[name], seen = [], make(None).fit(X, T, E), np.zeros((self.repeats, len(T)))
            for k, (r, a, b) in enumerate(folds): m = make(7 * k).fit(X.iloc[a], T[a], E[a]); self.bags[name].append(m); seen[r, b] = probit(m.predict(X.iloc[b]))
            self.oof[name] = [cindex(T, E, s) for s in seen]
        return self
    def predict(self, X):
        X, total = X[self.columns], 0.0
        for name, (weight, _) in self.members().items():
            one = probit(self.full[name].predict(X)); bag = self.bags[name]
            if bag: one = .5 * probit(sum(probit(m.predict(X)) / len(bag) for m in bag)) + .5 * one
            total = total + weight * probit(one)
        return rank01(total)

def by_day(table, day, value, old="drop"):
    """One measurement after taking the median of each day. Days before -365 are dropped, or counted as day -365 with old="clip".
    base: the reading nearest to day 0, up to day 14. recent: the last one after day 14. change: recent minus base."""
    t = table[[ID, day, value]].dropna(subset=[day]); t = t.assign(**{day: t[day].clip(lower=-365)}) if old == "clip" else t[t[day] >= -365]
    d = t.groupby([ID, day])[value].median().dropna().reset_index(); g = d.groupby(ID)[value]; out = g.agg(["last", "median", "mean", "max"])
    near = d[d[day] <= 14].assign(far=lambda z: z[day].abs()).sort_values([ID, "far", day]); out["base"] = near.groupby(ID)[value].first()
    out["recent"] = d[d[day] > 14].groupby(ID)[value].last(); out["change"] = out.recent - out.base
    return out

SITES, RECEPTORS = [f"METALOC{k}" for k in range(1, 7)], [f"RECSTATUS{k}" for k in (1, 2, 3)]

def grade_known(b): return b.HISTGRAD.where(b.HISTGRAD.between(1, 4))

def trio_tables(base, tabs):
    """Roman M's views of a patient. core: disease, prior care, ECOG, vitals and quality of life. full: core plus everything that was recorded.
    compact: full without vitals, ECG, adverse events, history and medications. tree: compact plus six raw columns. raw: the patient table alone."""
    b = base.set_index(ID); ids = b.index; plain = ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "HISTGRAD", "META", "LOC", *SITES, *RECEPTORS, *[f"THERAPY{k}" for k in range(1, 5)]]
    core = b[plain].astype(float).assign(HISTGRAD=grade_known(b), sites=b[SITES].sum(axis=1, min_count=1), history=np.log1p((-b.STAGEINITDAY).clip(0, 365 * 40)), stage_change=b.STAGEBSL - b.STAGEINIT)
    rest = b[["AEACNRIB", *TOTALS]].assign(AEACNRIB=b.AEACNRIB.fillna(0)).assign(**{f"ETHNIC_{k}": yes(b.ETHNIC == k) for k in (1, 2, 3, 97, 98)}); logs = []
    for block in SPARSE:
        c = b[[x for x in b if x.startswith(block)]].fillna(0); rest[block + "distinct"], rest[block + "total"] = (c > 0).sum(axis=1), c.sum(axis=1); logs.append(np.log1p(c))
    codes = {}
    for name, days, kinds in (("PriorMED", ["PTMEDSTARTDAY", "PTMEDENDDAY"], ["PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]), ("PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"], ["RADIOSET", "RADIOLOC"]), ("PriorSUR", ["SURGERYDAY"], ["SURGERYRESIDIS"])):
        t = tabs[name]; core[name + "_count"] = t.groupby(ID).size().reindex(ids, fill_value=0)
        for day in days: latest = t.groupby(ID)[day].max(); core[f"{name}_{day}_last"] = np.sign(latest) * np.log1p(latest.abs())
        codes |= {f"{kind}_{v}": tally(t, t[kind] == v).reindex(ids, fill_value=0) for kind in kinds for v in (0, 1, 2, 3, 4, 5, 6, 98, 99)}
    rest = pd.concat([rest, pd.DataFrame(codes, index=ids)], axis=1); vs = tabs["VS"]
    vs = vs.assign(BMI=vs.WEIGHT / (vs.HEIGHT.where(vs.HEIGHT.between(100, 230)) / 100) ** 2, PULSE=vs.SYSBP - vs.DIABP)
    for name, day, values in (("ECOG", "ECOGDAY", "ECOG"), ("VS", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT HEIGHT BMI PULSE"), ("ECG", "ECGDAY", "QTCFTIME QTINTERV QRSINTERV PRINTERV RRINTERV EGHEARTRAT"),
                              ("QS1", "QSDAY", "SCORE1 SCORE2 SCORE3"), ("QS2", "QSDAY", "SCORE4 SCORE5")):
        t = vs if name == "VS" else tabs[name]; days = t[[ID, day]].dropna().assign(d=lambda z: z[day].clip(lower=-365)).drop_duplicates([ID, "d"]); g = days.groupby(ID).d
        rest[[f"{name}_{x}" for x in ("visits", "first_day", "last_day", "span", "after_day_14")]] = pd.DataFrame(dict(n=g.size().reindex(ids, fill_value=0), a=g.min().reindex(ids), z=g.max().reindex(ids), span=(g.max() - g.min()).reindex(ids),
                                                                                                                     late=days[days.d > 14].groupby(ID).size().reindex(ids, fill_value=0)))
        for v in values.split():
            s = by_day(t, day, v, "clip").reindex(ids); home, away = (rest, ()) if name == "ECG" else (core, ("recent", "median")); order = ("base", "recent", "last", "change", "median")
            for x in order: (rest if x in away else home)[f"{name}_{v}_{x}"] = s[x]
    core, full = core.replace([np.inf, -np.inf], np.nan), pd.concat([core, rest, *logs], axis=1).replace([np.inf, -np.inf], np.nan).copy()
    compact = full[[c for c in full if not c.startswith(("VS_", "ECG_", "CM", "MH", "SAE", "CTC", "AEACNRIB", "THERAPY"))]]; six = ["STAGEINITDAY", *[f"THERAPY{k}" for k in range(1, 6)]]
    raw = b[["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "STAGEINITDAY", "META", "LOC", "HISTGRAD", *SITES, *RECEPTORS, *six[1:]]].astype(float).replace({"HISTGRAD": {99: np.nan}})
    return {k: v.astype(float) for k, v in dict(core=core, full=full, compact=compact, tree=compact.join(raw[six].add_prefix("raw_")), raw=raw).items()}

def domain_pair_table(base, tabs):
    """Malyshev Danil's 43 clinical columns. Here a baseline is the last reading up to day 7, and the three totals are percentiles inside the group
    that is being ranked, because a trial writes down more events than a clinic does."""
    b = base.set_index(ID); med, rad, sur = (tabs[t] for t in PRIOR_TABLES); n = lambda s: s.reindex(b.index).fillna(0).astype(float)
    def raw(table, day, value):
        d = table[[ID, day, value]].dropna().sort_values([ID, day]); g = d.groupby(ID)[value]; out = g.agg(["first", "last", "max", "mean"])
        out["base"] = d[d[day] <= 7].groupby(ID)[value].last(); out["base"] = out.base.fillna(out["first"]); return out.assign(change=out["last"] - out.base).reindex(b.index)
    vs = tabs["VS"].assign(BMI=lambda t: t.WEIGHT / (t.HEIGHT / 100) ** 2); ecog, s1, s2, s3 = raw(tabs["ECOG"], "ECOGDAY", "ECOG"), *(raw(tabs["QS1"], "QSDAY", f"SCORE{k}") for k in (1, 2, 3)); kg = raw(vs, "VSTESTDAY", "WEIGHT")
    A = pd.DataFrame(dict(age=b.AGEGROUP, meno=yes(b.MENOSTAT == 2), denovo=yes(b.STAGEINIT == 8), since=np.log1p((-b.STAGEINITDAY).clip(lower=0)), sites=b[SITES].sum(axis=1, min_count=1)))
    A[SITES + RECEPTORS] = b[SITES + RECEPTORS]; A["grade"] = b.HISTGRAD.where(b.HISTGRAD < 90); A[[f"THERAPY{k}" for k in range(1, 5)]] = b[[f"THERAPY{k}" for k in range(1, 5)]]
    A["ecog"], A["ecog_max"], A["lines"], A["stopped_pd"] = ecog.base, ecog["max"], n(med.groupby(ID).size()), yes(n(tally(med, med.PTMEDREAS == 1)) > 0)
    A["first_start"], A["last_end"], A["rad"], A["sur"] = med.groupby(ID).PTMEDSTARTDAY.min(), med.groupby(ID).PTMEDENDDAY.max(), n(rad.groupby(ID).size()), n(sur.groupby(ID).size())
    A["q1"], A["q2"], A["q5"], A["sysbp"] = s1.base, s2.base, raw(tabs["QS2"], "QSDAY", "SCORE5").base, raw(vs, "VSTESTDAY", "SYSBP")["mean"]
    A[["CTCCOUNT", "SAECOUNT", "MHCOUNT"]], A["dose_action"], A["bmi"] = b[["CTCCOUNT", "SAECOUNT", "MHCOUNT"]].rank(pct=True), yes(b.AEACNRIB.notna()), raw(vs, "VSTESTDAY", "BMI").base
    A["q1_change"], A["q3_change"], A["ecog_change"], A["weight_change"] = s1.change, s3.change, ecog.change, kg["last"] / kg["first"] - 1
    A["advanced_lines"], A["advanced"], A["META"] = n(tally(med, med.PTMEDSET == 3)), yes(n(tally(med, med.PTMEDSET == 3)) > 0), b.META
    return A.astype(float)

def recency_table(base, tabs):
    """goodpjw2008's columns: 43 on disease and prior therapy, which fades as exp(-years), then 14 averages of the visit tables."""
    b = base.set_index(ID); med, rad, sur = (tabs[t] for t in PRIOR_TABLES); n = lambda s: s.reindex(b.index).fillna(0).astype(float)
    fade = lambda day: np.exp(-(-day).clip(lower=0) / YEAR).reindex(b.index).fillna(0)
    newest = lambda t, day, rows=slice(None): t[rows].groupby(ID)[day].max(); end, began = med.PTMEDENDDAY, med.PTMEDSTARTDAY; has = lambda rows: yes(n(tally(med, rows)) > 0)
    A = pd.DataFrame(dict(age=b.AGEGROUP, premeno=yes(b.MENOSTAT == 1), denovo=yes(b.STAGEINIT == 8), since=np.log1p((-b.STAGEINITDAY).clip(lower=0)), meta=b.META, loc=b.LOC))
    A[SITES] = b[SITES]; A["sites"] = b[SITES].sum(axis=1, min_count=1); A[RECEPTORS] = b[RECEPTORS]; A["grade"], A["THERAPY1"], A["THERAPY3"] = grade_known(b), b.THERAPY1, b.THERAPY3
    A["lines"], A["stopped_pd"], A["best_pd"], A["advanced"] = n(med.groupby(ID).size()), n(tally(med, med.PTMEDREAS == 1)), n(tally(med, med.PTMEDBRESP == 4)), n(tally(med, med.PTMEDSET == 3))
    A["f_end"], A["f_start"], A["f_first"] = fade(newest(med, "PTMEDENDDAY").fillna(newest(med, "PTMEDSTARTDAY"))), fade(newest(med, "PTMEDSTARTDAY")), fade(med.groupby(ID).PTMEDSTARTDAY.min())
    A["f_rad"], A["f_sur"], A["f_relapse"] = fade(newest(rad, "RADIOENDDAY")), fade(newest(sur, "SURGERYDAY")), fade(b.STAGEINITDAY.where(b.STAGEINIT != 8))
    for name, rows in (("f_pd", med.PTMEDREAS == 1), ("f_adjuvant", med.PTMEDSET == 1), ("f_class5", med.PTMEDNAM == 5)): A[name] = fade(newest(med, "PTMEDENDDAY", rows))
    ecog = by_day(tabs["ECOG"], "ECOGDAY", "ECOG").reindex(b.index); A[["ecog", "ecog_last", "ecog_max"]] = ecog[["base", "last", "max"]]
    A["within_1y"], A["within_6m"], A["pd_1y"], A["adv"] = has((end > -365) | end.isna()), has((end > -183) | end.isna()), has((med.PTMEDREAS == 1) & (end > -365)), has(med.PTMEDSET == 3); A["adv_or_pd"] = A[["adv", "pd_1y"]].max(axis=1)
    self_reported = [("QS1", 1), ("QS1", 2), ("QS1", 3), ("QS2", 4), ("QS2", 5)]; vs, ecg = tabs["VS"], tabs["ECG"]; height = vs.HEIGHT.where(vs.HEIGHT.between(130, 210)).groupby(vs[ID]).median()
    vs = vs.assign(PULSE=vs.SYSBP - vs.DIABP, BMI=vs.WEIGHT / (vs[ID].map(height) / 100) ** 2); ecg = ecg.assign(QTCFTIME=ecg.QTCFTIME.clip(300, 650), RRINTERV=ecg.RRINTERV.clip(300, 1600)); kg = by_day(vs, "VSTESTDAY", "WEIGHT")
    for v in ("PULSE", "SYSBP", "HRTRATE", "BMI"): A["mean_" + v] = by_day(vs, "VSTESTDAY", v)["mean"]
    A["weight_change"] = 100 * kg.change / kg.base; A["mean_RR"], A["mean_QTCF"], A["change_QT"] = by_day(ecg, "ECGDAY", "RRINTERV")["mean"], by_day(ecg, "ECGDAY", "QTCFTIME")["mean"], by_day(ecg, "ECGDAY", "QTINTERV").change
    for t, k in self_reported: A[f"mean_SCORE{k}"] = by_day(tabs[t], "QSDAY", f"SCORE{k}")["mean"]
    A["mean_ecog"] = ecog["mean"]
    return A.astype(float)

MEASURED = 14                                                                # the last 14 columns of recency_table

def landmark_table(base, tabs):
    """AlekseiProvorov's columns for SurvivalPFN. Visits count in two windows only, day -45 to 14 and day 56 to 99, so that patients with many visits and with few mean the same thing."""
    b = base.set_index(ID); med = tabs["PriorMED"].sort_values([ID, "PTMEDSTARTDAY"]); med = med[med.PTMEDSTARTDAY <= 0]; g = med.groupby(ID); known = lambda flag, col: yes(flag).where(b[col].notna())
    among = lambda ids: pd.Series(b.index.isin(ids).astype(float), index=b.index); n = lambda s: s.reindex(b.index).fillna(0); grade = grade_known(b)
    A = b[["AGEGROUP", "MENOSTAT", "META", "LOC", "STAGEINIT", "STAGEBSL", *SITES, *RECEPTORS, *[f"THERAPY{k}" for k in range(1, 5)]]].astype(float)
    A["grade_high"], A["old"], A["denovo"], A["late_stage"] = yes(grade >= 3).where(grade.notna()), known(b.AGEGROUP >= 4, "AGEGROUP"), known(b.STAGEINIT == 8, "STAGEINIT"), known(b.STAGEINIT >= 5, "STAGEINIT")
    A["sites"], A["since"], A["new"] = b[SITES].sum(axis=1, min_count=1), np.log1p((-b.STAGEINITDAY).clip(lower=0) / YEAR), known(b.STAGEINITDAY >= -365, "STAGEINITDAY")
    A["prior"], A["classes"], A["lines"] = among(med[ID]), n(g.PTMEDNAM.nunique()), np.log1p(n(g.size()))
    for k in (1, 2, 3): A[f"setting{k}"] = among(med[ID][med.PTMEDSET == k])
    for c in ("PTMEDBRESP", "PTMEDREAS"): A["last_" + c] = g[c].last()                          # .last() skips blanks
    end = med[med.PTMEDENDDAY <= 0].groupby(ID).PTMEDENDDAY.max(); A["pd"] = among(med[ID][(med.PTMEDREAS == 1) | (med.PTMEDBRESP == 4)]); A["free"], A["ended_lately"] = np.log1p(-end / YEAR), yes(end >= -365)
    A["radiation"], A["surgery"] = among(tabs["PriorRAD"][ID]), among(tabs["PriorSUR"][ID])
    def windows(t, day, value, name):
        d = t.assign(value=value)[[ID, day, "value"]].dropna(); A[name + "_base"], A[name + "_last"] = (d[d[day].between(*w)].groupby(ID).value.median() for w in ((-45, 14), (56, 99)))
        return A[name + "_last"] - A[name + "_base"]
    names = []
    for t, day, c, scale, zero in (("ECOG", "ECOGDAY", "ECOG", 1 / 4, 0), ("QS1", "QSDAY", "SCORE1", -.01, 1), ("QS1", "QSDAY", "SCORE2", -.01, 1), ("QS1", "QSDAY", "SCORE3", .01, 0), ("QS2", "QSDAY", "SCORE4", .01, 0), ("QS2", "QSDAY", "SCORE5", -.01, 1)):
        A[c + "_change"] = windows(tabs[t], day, (tabs[t][c] * scale + zero).clip(0, 1), c); names.append(c)      # every score from 0 (well) to 1 (ill)
    for w in ("base", "last", "change"): A["burden_" + w] = A[[f"{c}_{w}" for c in names[1:]]].mean(axis=1)
    for w in ("base", "last"): A["unwell_" + w] = yes(A["ECOG_" + w] > 0).where(A["ECOG_" + w].notna())
    vs = tabs["VS"]; pulse = vs.SYSBP - vs.DIABP
    for c, v in (("WEIGHT", vs.WEIGHT), ("HRTRATE", vs.HRTRATE), ("SYSBP", vs.SYSBP), ("pulse", pulse), ("rate_to_pressure", vs.HRTRATE / vs.SYSBP.replace(0, np.nan))): windows(vs, "VSTESTDAY", v, c)
    A["weight_change"] = (A.WEIGHT_last - A.WEIGHT_base) / A.WEIGHT_base.replace(0, np.nan)
    return A.astype(float).replace([np.inf, -np.inf], np.nan)

def scaling(centre="mean", ddof=1, floor=None, percentiles=True, limit=None):
    """Median fill without a flag for missing values, then z-scores. floor: smallest spread to divide by. limit: cut the z-scores there."""
    def fitted(X):
        X = X.astype(float); X = X.loc[:, X.nunique() > 1] if limit else X; cols, med, band = X.columns, X.median().fillna(0), (X.quantile(.01), X.quantile(.99))
        fill = lambda X: (X[cols].astype(float).clip(*band, axis=1) if percentiles else X[cols].astype(float)).fillna(med)
        Z = fill(X); mid = Z.mean() if centre == "mean" else med; sd = Z.std(ddof=ddof); sd = sd.clip(lower=floor) if floor else sd.replace(0, 1)
        return lambda X: ((fill(X) - mid) / sd).clip(*((-limit, limit) if limit else (None, None))).values
    return fitted

class LineCox(Ranker):
    """Ridge Cox with a free choice of scaling; the loss is a mean over events. by_opponents (caoyupeng): an event counts as often as there are patients it should be ranked before."""
    def __init__(self, l2, cols=None, scale=Scaler, by_opponents=False): self.l2, self.cols, self.make, self.opp = l2, cols, scale, by_opponents
    def learn(self, X, T, E):
        self.scale = self.make(X); o = np.argsort(-T, kind="stable"); Z, t, e = self.scale(X)[o], T[o], E[o]; n = len(t); end = np.searchsorted(-t, -t, "right") - 1
        if self.opp: later = np.searchsorted(-t, -t, "left"); same = pd.Series(1 - e).groupby(t).transform("sum").values; e = e * (later + same)
        e = e / e.sum()
        def loss(beta):
            eta = Z @ beta; eta = eta - eta.max(); w = np.exp(eta); at_risk = np.cumsum(w)[end]; pull = np.cumsum(np.bincount(end, e / at_risk, n)[::-1])[::-1]
            return e @ (np.log(at_risk) - eta) + .5 * self.l2 * beta @ beta, Z.T @ (w * pull - e) + self.l2 * beta
        self.beta = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 1000}).x
    def risk(self, X): return self.scale(X) @ self.beta

class LinePairs(Ranker):
    """A straight line fitted on pairs: who should come before whom. balance (caoyupeng): a pair counts less when its patients are in many pairs. most (goodpjw2008): use a random part of the pairs."""
    def __init__(self, l2, cols=None, balance=False, most=None): self.l2, self.cols, self.balance, self.most = l2, cols, balance, most
    def learn(self, X, T, E):
        self.scale = Scaler(X); Z, pairs, n = self.scale(X), PairEngine(T, E), len(T); i, j = pairs.i, pairs.j
        if self.most and len(i) > self.most: some = np.random.default_rng(0).choice(len(i), self.most, replace=False); i, j = i[some], j[some]
        size = np.bincount(np.r_[i, j], minlength=n); w = 1 / np.sqrt(size[i] * size[j]) if self.balance else np.ones(len(i)); w = w / w.sum()
        def loss(beta):
            s = Z @ beta; d = s[j] - s[i]; g = w * expit(d)
            return w @ np.logaddexp(0, d) + .5 * self.l2 * beta @ beta, Z.T @ (np.bincount(j, g, n) - np.bincount(i, g, n)) + self.l2 * beta
        self.beta = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    def risk(self, X): return self.scale(X) @ self.beta

def still_watched(T, E, day):
    """Chance that a patient has not dropped out before `day` (Kaplan-Meier with progression and dropout swapped)."""
    days, at, size = np.unique(T, return_inverse=True, return_counts=True); left = size[::-1].cumsum()[::-1]
    return np.r_[1, np.cumprod(1 - np.bincount(at, 1 - E) / left)][np.searchsorted(days, day, side="left")]

def cat_yes_no(seed=0, trees=250, depth=4, rate=.035, l2=12):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=trees, depth=depth, learning_rate=rate, l2_leaf_reg=l2, random_seed=seed, thread_count=4, verbose=False, allow_writing_files=False)

def hist_yes_no():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=5, learning_rate=.045, l2_regularization=6)

class ByDay(Ranker):
    """"Has the disease progressed before day h?" for several h, averaged. Who dropped out before h is left out, and the others weigh more in return."""
    def __init__(self, days, make=cat_yes_no, cols=None): self.days, self.make, self.cols = days, make, cols
    def learn(self, X, T, E):
        X, self.models = X.values.astype(float), []
        for h in self.days:
            early = (E == 1) & (T < h); known = early | (T >= h); w = 1 / still_watched(T, E, np.minimum(T[known], h)).clip(min=.2)
            self.models.append(self.make().fit(X[known], early[known], sample_weight=w))
    def risk(self, X): return np.mean([m.predict_proba(X.values.astype(float))[:, 1] for m in self.models], axis=0)

class Filled(Ranker):
    """Fills blanks with the training medians before the model sees them, so that a missing value cannot act as a signal (Malyshev Danil, goodpjw2008)."""
    def __init__(self, inner, cols=None): self.inner, self.cols = inner, cols
    def learn(self, X, T, E): self.med = X.median().fillna(0); self.inner.fit(X.fillna(self.med), T, E)
    def risk(self, X): return self.inner.predict(X.fillna(self.med))

class CatCox(Ranker):
    """CatBoost with the Cox loss (Roman M)."""
    def __init__(self, seed, cols=None): self.seed, self.cols = seed, cols
    def learn(self, X, T, E):
        from catboost import CatBoostRegressor
        self.m = CatBoostRegressor(loss_function="Cox", iterations=420, depth=4, learning_rate=.035, l2_leaf_reg=12, random_seed=self.seed, thread_count=4, verbose=False, allow_writing_files=False).fit(X.values, np.where(E == 1, T, -T))
    def risk(self, X): return self.m.predict(X.values)

class SurvivalPFN(Ranker):
    """SurvivalPFN v0.1 (Shi-ang Qi, Vahid Balazadeh and collaborators): a transformer trained on synthetic survival tables that reads our training patients as context. Runs on the CPU. Ranks by median and by mean time without progression, one half each."""
    SHA = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
    def learn(self, X, T, E):
        import hashlib, pathlib, sys, torch
        folder = pathlib.Path(os.environ.get("NOVARTIS_PFN_PATH", "/kaggle/input")); weights = next(folder.rglob("survivalpfn_v0.1.pt")); assert hashlib.sha256(weights.read_bytes()).hexdigest() == self.SHA
        sys.path.insert(0, str(next(folder.rglob("survival_estimator.py")).parent.parent)); os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        from survivalpfn import SurvivalEstimator
        torch.manual_seed(19); self.use = X.columns[X.nunique() > 1]; self.m = SurvivalEstimator(device="cpu", model_path=str(weights)).fit(X=X[self.use].values.astype(np.float32), T=(T - 99).astype(np.float32), delta=E.astype(np.float32))
    def risk(self, X): curve = self.m.predict_event_distribution(X[self.use].values.astype(np.float32)); return .5 * rank01(-curve.median().detach().numpy()) + .5 * rank01(-curve.rmst().detach().numpy())

class IntervalHazard(Ranker):
    """caoyupeng's discrete hazard: one row per patient and interval survived so far, and CatBoost says whether the disease progresses in it. Early intervals count more."""
    edges, share = np.array([0, 90, 180, 365, 540, 730, 1095, 1825, np.inf]), np.array([1.2, 1.2, 1.1, 1.0, .9, .8, .7, .5])
    def __init__(self, settings): self.settings = settings                      # (seed, depth, l2) of each model
    def learn(self, X, T, E):
        t = T - 99; who, k = np.nonzero(t[:, None] > self.edges[:-1]); now = (t[who] <= self.edges[k + 1]) & (E[who] == 1); rows = np.column_stack([X.values[who], k])
        self.models = [cat_yes_no(seed, 320, depth, .035, l2).fit(rows, now.astype(int)) for seed, depth, l2 in self.settings]
    def risk(self, X):
        n, K = len(X), len(self.share); rows = np.column_stack([np.tile(X.values, (K, 1)), np.repeat(np.arange(K), n)]); total = 0
        for m in self.models: free = np.cumprod(1 - m.predict_proba(rows)[:, 1].reshape(K, n).clip(1e-6, 1 - 1e-6), axis=0); total = total + rank01(-self.share @ free) / len(self.models)
        return total

class BaggedHazard(Ranker):
    """IntervalHazard on 25 folds and on everybody, one half each."""
    def __init__(self, cols=None): self.cols = cols
    def learn(self, X, T, E):
        layer = 4 * E.astype(int) + pd.qcut(T, 4, labels=False); folds = RepeatedStratifiedKFold(n_splits=HAZARD_BAGS[0], n_repeats=HAZARD_BAGS[1], random_state=2026).split(X, layer)
        self.bag = [IntervalHazard([(11 + k // 5, 4, 15.0), (47 + k // 5, 3, 18.0)]).fit(X.iloc[a], T[a], E[a]) for k, (a, _) in enumerate(folds)]
        self.all = IntervalHazard([(11, 4, 15.0), (29, 3, 18.0), (47, 4, 16.0), (73, 3, 16.0), (101, 4, 14.0), (131, 3, 15.0)]).fit(X, T, E)
    def risk(self, X): return rank01(np.mean([rank01(m.predict(X)) for m in self.bag], axis=0)) + rank01(self.all.predict(X))

SHARES = pd.DataFrame({"kalidenaiarys: wide panel": (.39, .42), "Roman M: clinical Cox trio": (.20, .21), "AlekseiProvorov: day 100": (.19, .21), "caoyupeng: probit ensemble": (.10, .08),
                       "caoyupeng: interval hazard": (.05, .04), "Malyshev Danil: domain pair": (.03, .02), "goodpjw2008: compact models, registry": (.04, 0), "caoyupeng: wide clinical models, trial": (0, .02)}, index=["registry", "trial"]).T

WEEKS = (180, 250, 350, 450, 600, 800, 1100)                                  # goodpjw2008's seven horizons, in days

YEARS = (182, 365, 548, 730)                                                 # AlekseiProvorov's four

class ClinicalTrio:
    """Roman M's recipe: CatBoost Cox, "progressed by day h?" and ridge Cox on three views of the patient, then a boosted and a plain Cox model. caoyupeng fits it with five seeds instead of three."""
    seeds, days = (512, 539, 584, 617, 701), (249, 399, 639)
    mix = {"registry": {("full", "cat"): .325, ("core", "cat"): .10, ("full", "line"): .075, ("core", "days"): .20, ("full", "days"): .30}, "trial": {("core", "cat"): .36, ("full", "cat"): .12, ("core", "line"): .12, ("core", "days"): .40}}
    def fit(self, V, T, E):
        def filled_enough(X): return list(X.columns[(X.nunique(dropna=False) > 1) & (X.notna().sum() >= 12) & (X.fillna(0) != 0).sum().ge(8)])
        self.models = {}
        for view in ("core", "full", "compact"):
            X = V[view]; cols = filled_enough(X); steady = scaling("median", floor=.25)
            self.models[view, "line"] = [LineCox(.30 if view == "core" else .60, cols, steady).fit(X, T, E)]
            self.models[view, "cat"] = [CatCox(s, cols).fit(X, T, E) for s in self.seeds]
            self.models[view, "days"] = [ByDay(self.days, lambda s=s: cat_yes_no(s), cols).fit(X, T, E) for s in self.seeds]
        self.tree = XGBCox(seed=57, rounds=300).fit(V["tree"], T, E); self.plain = LineCox(.1, None, scaling(ddof=0, percentiles=False, limit=5)).fit(V["raw"], T, E); return self
    def predict(self, V, study):
        rank = lambda view, kind: rank01(np.mean([m.predict(V[view]) for m in self.models[view, kind]], axis=0))
        panel = .65 * sum(w * rank(*k) for k, w in self.mix[study].items()) + .35 / 3 * sum(rank("compact", kind) for kind in ("cat", "days", "line"))
        return .63 * panel + .22 * rank01(self.tree.predict(V["tree"])) + .15 * rank01(self.plain.predict(V["raw"]))

class PublicBlend:
    """fit on the training patients, then predict for the patients of one study type at a time. `parts` keeps the ranks of the seven models."""
    def __init__(self, pfn=False): self.pfn = pfn
    def tables(self, base, tabs):
        tabs = {k: tabs[k].reindex(columns=c).astype({x: float for x in c if x != ID}) for k, c in self.layout.items()}      # a table can be empty for one study type: keep its columns, as numbers
        F = build_features(base, tabs, False).reset_index(drop=True); return dict(wide=F, probit=probit_table(base, tabs), trio=trio_tables(base, tabs), pair=domain_pair_table(base, tabs), recent=recency_table(base, tabs), landmark=landmark_table(base, tabs) if self.pfn else None)
    def fit(self, base, tabs, T, E, repeats=10):
        self.layout = {k: list(t.columns) for k, t in tabs.items()}; X = self.tables(base, tabs); F = X["wide"][usable_columns(X["wide"])]; self.wide = list(F); menu = feature_sets(list(F)); core = menu["CORE"]; clinical = [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]; few = list(X["recent"])[:-MEASURED]
        steps = dict(panel=lambda: ForkClinical(core, menu["NOSCHED"]).fit(F, T, E),
                     trio=lambda: ClinicalTrio().fit(X["trio"], T, E),
                     cox=lambda: CoxRidge(.15, clinical).fit(F, T, E), cox_opponents=lambda: LineCox(.25, clinical, by_opponents=True).fit(F, T, E), pairs_balanced=lambda: LinePairs(.30, clinical, balance=True).fit(F, T, E),
                     by_year=lambda: ByDay(YEARS, hist_yes_no, clinical).fit(F, T, E),
                     probit=lambda: ProbitEnsemble(repeats).fit(X["probit"], T, E), hazard=lambda: BaggedHazard(usable_columns(X["probit"])).fit(X["probit"], T, E),
                     pair_cox=lambda: Filled(CoxRidge(.3)).fit(X["pair"], T, E), pair_trees=lambda: Filled(ETMart()).fit(X["pair"], T, E),
                     wide_days=lambda: Filled(ByDay(WEEKS), clinical).fit(F, T, E), few_days=lambda: [Filled(ByDay(WEEKS, lambda s=s: cat_yes_no(s)), few).fit(X["recent"], T, E) for s in range(3)],
                     more_days=lambda: [Filled(ByDay(WEEKS, lambda s=s: cat_yes_no(s))).fit(X["recent"], T, E) for s in range(3)], few_pairs=lambda: Filled(LinePairs(.5, most=400_000), few).fit(X["recent"], T, E))
        if self.pfn: steps["pfn"] = lambda: SurvivalPFN().fit(X["landmark"], T, E)
        self.m, self.seconds = {}, {}
        for name, step in steps.items(): t0 = time.time(); self.m[name] = step(); self.seconds[name] = round(time.time() - t0)
        return self
    def predict(self, base, tabs, study):
        X = self.tables(base, tabs); X["wide"] = X["wide"].reindex(columns=self.wide); m = self.m; r = lambda name, table: rank01(m[name].predict(X[table])); bag = lambda name: rank01(np.mean([rank01(k.predict(X["recent"])) for k in m[name]], axis=0)); wide = r("panel", "wide")
        if study == "trial":
            cox = rank01(.65 * r("cox", "wide") + .35 * r("cox_opponents", "wide")); day100 = .65 * wide + .35 * cox
            if self.pfn: day100 = .65 * day100 + .35 * rank01(m["pfn"].predict(X["landmark"]))
            last = .40 * r("cox_opponents", "wide") + .30 * r("pairs_balanced", "wide") + .30 * r("wide_days", "wide")
        else: day100 = .65 * wide + .35 * r("by_year", "wide"); last = bag("few_days") + bag("more_days") + r("few_pairs", "recent")
        ranks = [wide, rank01(m["trio"].predict(X["trio"], study)), rank01(day100), r("probit", "probit"), r("hazard", "probit"), rank01(r("pair_cox", "pair") + r("pair_trees", "pair"))]
        share = SHARES[study][SHARES[study] > 0]; self.parts = pd.DataFrame(np.column_stack([*ranks, rank01(last)]), columns=share.index); return rank01(self.parts.values @ share.values)
