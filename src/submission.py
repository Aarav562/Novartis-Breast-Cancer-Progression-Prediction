"""Current submission: our registry model for registry patients, the public blend for the trial.

Trial patients get exactly what submission 7 (public 0.72) gave them, so a change in score
can only come from the registry side.
"""
import numpy as np

from pipeline import load_split, rank_average
from public_blend import PublicBlend
from registry import registry_risk, registry_views

# Set before scoring, not tuned.
REGISTRY_WEIGHTS = dict(public=0.5, textbook=0.25, history=0.25)


def registry_blend(parts, weights=REGISTRY_WEIGHTS):
    total = sum(w * rank_average([np.round(parts[n], 9)]) for n, w in weights.items())
    return rank_average([np.round(total, 9)])


def fit_predict(train, train_tables, test, test_tables, seeds=3, jobs=4, repeats=10, pfn=True):
    time, event = train.PROGRESSDAY.to_numpy(float), train.PROGRESS.to_numpy(int)
    public = PublicBlend(pfn).fit(train, train_tables, time, event, repeats=repeats)
    print("public blend, seconds per part:", public.seconds, flush=True)
    views, out = registry_views(train, train_tables), np.full(len(test), np.nan)
    for study, name in ((1, "trial"), (2, "registry")):
        rows = np.flatnonzero(test.STUDYTYPE == study)
        if not len(rows):
            continue
        part = test.iloc[rows].reset_index(drop=True)
        tables = {k: t[t.USUBJID.isin(part.USUBJID)].reset_index(drop=True)
                  for k, t in test_tables.items()}
        out[rows] = public.predict(part, tables, name)
        if study == 2:
            ours = registry_risk(views, time, event, registry_views(part, tables), seeds, jobs)
            out[rows] = registry_blend(dict(ours, public=out[rows]))
    return out
