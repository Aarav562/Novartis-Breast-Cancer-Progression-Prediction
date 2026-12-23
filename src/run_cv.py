"""Repeated, event-stratified cross-validation.

  python src/run_cv.py tune      pick hyper-parameters (folds seeded 1000+)
  python src/run_cv.py report    score the chosen models (folds seeded 0+)
  python src/run_cv.py registry  current registry model vs the public blend (folds seeded
                                 5000+ and held-out patient types); about 25 minutes
  python src/run_cv.py anchor    submission 6 vs its parts (folds seeded 4000+ and
                                 held-out patient types); about 25 minutes
  python src/run_cv.py blend     submission 5 vs its parts (folds seeded 3000+ and
                                 held-out patient types)
  python src/run_cv.py overfit   PCA, PLS, lasso, bagging, SVD: held-out score vs training gap
  python src/run_cv.py final     finalists on fresh folds (seeded 2000+)
  python src/run_cv.py v2        compare the five-model ensemble with the first submission
  python src/run_cv.py shift     train on one patient type, test on a different one
  python src/run_cv.py nested    re-tune inside every training fold, which shows
                                 how much the fixed settings flatter the score
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
import broad as B
import compact as C
import ensemble as E
import experiments as X_
import pipeline as P
import pseudo as Q
import public_blend as A
import rankers as K
import registry as G
import submission as S8
import submission_6 as S
from history_features import build_history_features

JOBS = 7  # leaves room to run two modes side by side on 16 threads
FOLDS = 5


def cindex(time, event, risk):
    """Harrell's C exactly as defined on the competition's Evaluation page."""
    t, e, r = np.asarray(time), np.asarray(event).astype(bool), np.asarray(risk)
    ok = e[:, None] & ((t[:, None] < t) | ((t[:, None] == t) & ~e))
    diff = r[:, None] - r
    return ((diff > 0)[ok].sum() + 0.5 * (diff == 0)[ok].sum()) / ok.sum()


def splits(time, event, repeats, seed0):
    """Stratify on event status crossed with tertiles of time."""
    tert = pd.Series(time).groupby(np.asarray(event)).transform(
        lambda s: pd.qcut(s, 3, labels=False)).to_numpy()
    strata = np.asarray(event) * 3 + tert
    for r in range(repeats):
        kf = StratifiedKFold(FOLDS, shuffle=True, random_state=seed0 + r)
        for k, (a, b) in enumerate(kf.split(strata, strata)):
            yield r, k, a, b


def load():
    main, tables = P.load_split("data", "train")
    return P.build_features(main, tables), main.PROGRESSDAY.to_numpy(), main.PROGRESS.to_numpy()


def summarise(df):
    """Mean over folds; SD is between repeats (each repeat averaged over folds)."""
    by_rep = df.groupby("repeat").mean().drop(columns="fold")
    return pd.DataFrame({"mean": by_rep.mean(), "sd_repeats": by_rep.std(),
                         "sd_folds": df.drop(columns=["repeat", "fold"]).std()}).round(4)


def tune(repeats=3):
    X, t, e = load()
    grid = {f"cox pen={p}": P.RidgeCox(p) for p in (0.01, 0.03, 0.1, 0.3, 1.0)}
    for obj in ("cox", "aft"):
        for depth in (1, 2, 3):
            for rounds in (100, 200, 400):
                grid[f"gb_{obj} d={depth} n={rounds}"] = P.BoostedSurvival(obj, rounds, depth)

    def one(r, k, a, b):
        row = dict(repeat=r, fold=k)
        for name, m in grid.items():
            row[name] = cindex(t[b], e[b], m.fit(X.iloc[a], t[a], e[a]).predict(X.iloc[b]))
        return row
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(*s) for s in splits(t, e, repeats, 1000)))
    print(summarise(df).to_string())


def report(repeats=10):
    X, t, e = load()
    portable = X.drop(columns=P.COLLECTION_DEPENDENT)
    # Rough stand-in for trial participants: good performance status and fully
    # assessed. It is still registry data, so it is a sanity check, not a test.
    trial_like = ((X.ECOG_last <= 1) & X.qtcf_last.notna() & X.SCORE1_last.notna()).to_numpy()
    print(f"trial-like patients: {trial_like.sum()} of {len(X)}")

    def one(r, k, a, b):
        row, pred = dict(repeat=r, fold=k), {}
        for tag, F in (("", X), (" [portable]", portable)):
            A, B = F.iloc[a], F.iloc[b]
            c = P.RidgeCox(**P.COX).fit(A, t[a], e[a]).predict(B)
            g1 = P.BoostedSurvival(**P.GB_COX, seeds=3).fit(A, t[a], e[a]).predict(B)
            g2 = P.BoostedSurvival(**P.GB_AFT, seeds=3).fit(A, t[a], e[a]).predict(B)
            gb = P.rank_average([g1, g2])
            pred.update({"cox" + tag: c, "gb_cox" + tag: g1, "gb_aft" + tag: g2,
                         "gb_avg" + tag: gb, "blend" + tag: P.rank_average([c, gb])})
        row.update({n: cindex(t[b], e[b], p) for n, p in pred.items()})
        s = trial_like[b]
        row.update({n + " {trial-like}": cindex(t[b][s], e[b][s], p[s])
                    for n, p in pred.items() if "[" not in n or n.startswith("blend")})
        return row
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(*s) for s in splits(t, e, repeats, 0)))
    df.to_csv("outputs/cv_folds.csv", index=False)
    print(summarise(df).to_string())
    for a, b in (("blend", "cox"), ("blend", "gb_avg"), ("cox", "gb_avg"),
                 ("blend", "blend [portable]")):
        d = df[a] - df[b]
        print(f"{a} - {b}: {d.mean():+.4f}, wins {(d > 0).mean():.0%} of {len(d)} folds")


def nested(repeats=5):
    X, t, e = load()
    cox = [P.RidgeCox(p) for p in (0.03, 0.1, 0.3, 1.0)]
    gbs = {o: [P.BoostedSurvival(o, n, d) for d in (1, 2) for n in (100, 200)]
           for o in ("cox", "aft")}

    def best(models, a, seed):
        score = np.zeros(len(models))
        for _, _, i, j in splits(t[a], e[a], 1, seed):
            i, j = a[i], a[j]
            score += [cindex(t[j], e[j], m.fit(X.iloc[i], t[i], e[i]).predict(X.iloc[j]))
                      for m in models]
        return models[int(score.argmax())].fit(X.iloc[a], t[a], e[a])

    def one(r, k, a, b):
        c, g1, g2 = (best(m, a, 5000 + r).predict(X.iloc[b])
                     for m in (cox, gbs["cox"], gbs["aft"]))
        gb = P.rank_average([g1, g2])
        pred = dict(cox=c, gb_avg=gb, blend=P.rank_average([c, gb]))
        return dict(repeat=r, fold=k, **{n: cindex(t[b], e[b], p) for n, p in pred.items()})
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(*s) for s in splits(t, e, repeats, 0)))
    print(summarise(df).to_string())


def _old_and_new(X_old, X, t, e, a, b, seeds):
    """Predictions for rows b from the first submission's recipe and the current one."""
    A, B = X_old.iloc[a], X_old.iloc[b]
    gb = [P.BoostedSurvival(**c, seeds=3).fit(A, t[a], e[a]).predict(B)
          for c in (P.GB_COX, P.GB_AFT)]
    cox = P.RidgeCox(**P.COX).fit(A, t[a], e[a]).predict(B)
    parts = E.predict_parts(X.iloc[a], t[a], e[a], X.iloc[b], seeds=seeds)
    return dict(first_submission=P.rank_average([cox, P.rank_average(gb)]), **parts,
                ensemble=E.blend(parts))


def _load_both():
    main, tables = P.load_split("data", "train")
    X_old = P.build_features(main, tables).drop(columns=P.COLLECTION_DEPENDENT)
    return main, X_old, build_history_features(main, tables)


def v2(repeats=6):
    main, X_old, X = _load_both()
    t, e = main.PROGRESSDAY.to_numpy(), main.PROGRESS.to_numpy()

    def one(r, k, a, b):
        pred = _old_and_new(X_old, X, t, e, a, b, seeds=1)
        return dict(repeat=r, fold=k, **{n: cindex(t[b], e[b], p) for n, p in pred.items()})
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(*s) for s in splits(t, e, repeats, 0)))
    df.to_csv("outputs/cv_folds_v2.csv", index=False)
    print(summarise(df).to_string())
    d = df.ensemble - df.first_submission
    print(f"ensemble - first submission: {d.mean():+.4f}, wins {(d > 0).mean():.0%} of {len(d)}")


def _patient_types(main, X_old):
    """No trial patients are labelled, so whole patient types are held out instead."""
    return {
        "fit and fully assessed": ((X_old.ECOG_last <= 1) & X_old.qtcf_last.notna()
                                   & X_old.SCORE1_last.notna()),
        "premenopausal or <50": (main.MENOSTAT == 1) | (main.AGEGROUP == 1),
        "on anastrozole/letrozole": main.THERAPY2 == 1,
        "on fulvestrant": main.THERAPY1 == 1,
        "metastatic at diagnosis": main.STAGEINIT == 8,
        "age 70+": main.AGEGROUP >= 4,
    }


def shift():
    main, X_old, X = _load_both()
    t, e = main.PROGRESSDAY.to_numpy(), main.PROGRESS.to_numpy()
    held_out = _patient_types(main, X_old)

    def one(name, mask):
        a, b = np.flatnonzero(~mask), np.flatnonzero(mask)
        pred = _old_and_new(X_old, X, t, e, a, b, seeds=3)
        return dict(held_out=name, n=len(b), **{n: cindex(t[b], e[b], p) for n, p in pred.items()})
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(n, m.to_numpy()) for n, m in held_out.items()))
    print(df.round(3).to_string(index=False))
    print(df.drop(columns=["held_out", "n"]).mean().round(4).to_string())


def overfit(repeats=3):
    """Gap = training score minus held-out score; a big gap means memorised noise."""
    main, X_old, X = _load_both()
    t, e = main.PROGRESSDAY.to_numpy(), main.PROGRESS.to_numpy()
    small = X[X_.CLINICAL]
    counts = main.set_index("USUBJID")[[c for c in main if c.startswith(X_.COUNT_BLOCKS)]]
    methods = {
        "submission 1 ridge Cox": (X_old, P.RidgeCox(0.3)),
        "ridge Cox": (X, P.RidgeCox(1.0)),
        "kernel Cox": (X, K.KernelCox(0.02, 0.5)),
        "XGBoost AFT": (X, P.BoostedSurvival("aft", 300, 2)),
        "17 clinical features": (small, P.RidgeCox(0.1)),
        **{f"PCA {k}": (X, C.PCACox(k)) for k in (3, 5, 10, 20, 35)},
        **{f"PLS {k}": (X, X_.PLSRisk(k)) for k in (1, 2, 3)},
        **{f"elastic net {a}": (X, X_.ElasticNetRisk(a)) for a in (0.02, 0.05, 0.1)},
        "random-subspace bagging": (X, X_.SubspaceCox()),
        **{f"clinical + count SVD {k}": (small.join(counts), X_.CountSVDCox(k)) for k in (3, 8, 15)},
    }

    def one(name, F, model, a, b):
        model.fit(F.iloc[a], t[a], e[a])
        return dict(method=name, held_out=cindex(t[b], e[b], model.predict(F.iloc[b])),
                    train=cindex(t[a], e[a], model.predict(F.iloc[a])))
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(n, F, m, a, b) for n, (F, m) in methods.items()
                                     for _, _, a, b in splits(t, e, repeats, 1000)))
    df = df.groupby("method", sort=False).mean()
    print(df.assign(gap=df.train - df.held_out).round(4).to_string())


def final(repeats=6):
    main, X_old, X = _load_both()
    t, e = main.PROGRESSDAY.to_numpy(), main.PROGRESS.to_numpy()

    def one(r, k, a, b):
        old = _old_and_new(X_old, X, t, e, a, b, seeds=1)
        pca = C.pca_risk(X.iloc[a], t[a], e[a], X.iloc[b])
        pred = dict(submission_1=old["first_submission"], five_models=old["ensemble"], pca=pca,
                    pca_and_submission_1=P.rank_average([pca, old["first_submission"]]))
        return dict(repeat=r, fold=k, **{n: cindex(t[b], e[b], p) for n, p in pred.items()})
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(*s) for s in splits(t, e, repeats, 2000)))
    print(summarise(df).to_string())
    for other in ("submission_1", "five_models"):
        d = df.pca - df[other]
        print(f"pca - {other}: {d.mean():+.4f}, wins {(d > 0).mean():.0%} of {len(d)}")


def blend(repeats=3):
    main, tables = P.load_split("data", "train")
    t, e = main.PROGRESSDAY.to_numpy(), main.PROGRESS.to_numpy()
    X, X_old = B.build_broad_features(main, tables), P.build_features(main, tables)
    X_hist = build_history_features(main, tables)

    def one(kind, a, b):
        p = B.broad_parts(X.iloc[a], t[a], e[a], X.iloc[b])
        p["simple"] = P.fit_predict_v1(X_old.iloc[a], t[a], e[a], X_old.iloc[b],
                                       np.zeros(len(b)), seeds=3, nthread=1)
        p["history"] = C.pca_risk(X_hist.iloc[a], t[a], e[a], X_hist.iloc[b])
        pred = dict(submission_1=p["simple"], pca=p["history"], horizons=p["horizons"],
                    broad_panel=S.blend(p, weights=dict(panel=1.0)), blend=S.blend(p))
        return dict(kind=kind, **{n: cindex(t[b], e[b], r) for n, r in pred.items()})
    work = [("random folds", a, b) for _, _, a, b in splits(t, e, repeats, 3000)]
    work += [("patient types", np.flatnonzero(~m.to_numpy()), np.flatnonzero(m.to_numpy()))
             for m in _patient_types(main, X_old).values()]
    df = pd.DataFrame(Parallel(JOBS)(delayed(one)(*w) for w in work)).set_index("kind")
    print(df.groupby("kind").mean().round(4).T.to_string())
    print("blend beats submission 1:",
          (df.blend > df.submission_1).groupby("kind").agg(["sum", "size"]).to_dict("index"))


def anchor(repeats=2):
    """The public blend is fitted with fewer seeds and bags here, to keep the run time sane."""
    main, tables = P.load_split("data", "train")
    t, e = main.PROGRESSDAY.to_numpy(), main.PROGRESS.to_numpy()
    X = B.build_broad_features(main, tables)

    def rows(i):
        part = main.iloc[i].reset_index(drop=True)
        return part, {k: v[v.USUBJID.isin(part.USUBJID)].reset_index(drop=True)
                      for k, v in tables.items()}

    def one(kind, a, b):
        A.ClinicalTrio.seeds, A.HAZARD_BAGS = (512,), (2, 1)
        (train, train_tables), (test, test_tables) = rows(a), rows(b)
        F, F_test, cols = X.iloc[a], X.iloc[b], S.rmst_columns(X.iloc[a])
        parts = dict(
            ours=S.submission_5(F, train, train_tables, F_test, test, test_tables, 1, 2),
            rmst=Q.RMSTRanker().fit(F[cols], t[a], e[a]).predict(F_test[cols]),
            public=S.public_ranks(train, train_tables, test, test_tables, repeats=0))
        pred = dict(parts, blend=S.weighted_ranks(parts, S.ANCHOR))
        return dict(kind=kind, **{n: cindex(t[b], e[b], p) for n, p in pred.items()})
    work = [("random folds", a, b) for _, _, a, b in splits(t, e, repeats, 4000)]
    work += [("patient types", np.flatnonzero(~m.to_numpy()), np.flatnonzero(m.to_numpy()))
             for m in _patient_types(main, P.build_features(main, tables)).values()]
    df = pd.DataFrame(Parallel(3)(delayed(one)(*w) for w in work)).set_index("kind")
    print(df.groupby("kind").mean().round(4).T.to_string())
    for other in ("public", "ours"):
        print(f"blend beats {other}:", (df.blend > df[other]).groupby("kind").agg(["sum", "size"])
              .to_dict("index"))


def registry(repeats=2):
    """Same light settings for the public blend as in anchor()."""
    main, tables = P.load_split("data", "train")
    t, e = main.PROGRESSDAY.to_numpy(float), main.PROGRESS.to_numpy(int)
    views = G.registry_views(main, tables)

    def rows(i):
        part = main.iloc[i].reset_index(drop=True)
        return part, {k: v[v.USUBJID.isin(part.USUBJID)].reset_index(drop=True)
                      for k, v in tables.items()}

    def one(kind, a, b):
        A.ClinicalTrio.seeds, A.HAZARD_BAGS = (512,), (2, 1)
        parts = G.registry_risk({k: v.iloc[a] for k, v in views.items()}, t[a], e[a],
                                {k: v.iloc[b] for k, v in views.items()})
        parts["public"] = A.PublicBlend().fit(*rows(a), t[a], e[a], repeats=0).predict(
            *rows(b), "registry")
        pred = dict(parts, blend=S8.registry_blend(parts))
        return dict(kind=kind, **{n: cindex(t[b], e[b], p) for n, p in pred.items()})
    work = [("random folds", a, b) for _, _, a, b in splits(t, e, repeats, 5000)]
    work += [("patient types", np.flatnonzero(~m.to_numpy()), np.flatnonzero(m.to_numpy()))
             for m in _patient_types(main, P.build_features(main, tables)).values()]
    df = pd.DataFrame(Parallel(3)(delayed(one)(*w) for w in work)).set_index("kind")
    print(df.groupby("kind").mean().round(4).T.to_string())
    print("blend beats public:", (df.blend > df.public).groupby("kind").agg(["sum", "size"])
          .to_dict("index"))


if __name__ == "__main__":
    dict(tune=tune, report=report, nested=nested, v2=v2, shift=shift,
         overfit=overfit, final=final, blend=blend, anchor=anchor,
         registry=registry)[sys.argv[1]]()
