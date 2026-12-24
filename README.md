# Novartis-Breast-Cancer-Progression-Prediction

Ranks advanced breast cancer patients by risk of earlier progression, using data
up to day 99 ([competition](https://www.kaggle.com/competitions/novartis-breastcancer)).

## Current model
**Trial patients** get the public seven-model blend (`src/public_blend.py`, **third-party code**,
see Credits), exactly as in submission 7. **Registry patients** get a rank average:

| Weight | Part |
|---|---|
| 50% | The same public blend |
| 25% | Our textbook model: 50 clean clinical columns plus 8 features on time since treatment, speed of relapse, treatment resistance and spread |
| 25% | Our disease-history model (85 features) |

Each of our models (`src/registry.py`) averages a kernel Cox model, a pairwise ranker, "progressed
by day h" classifiers, a boosted failure-time model and models of progression-free time. The
weights and the acceptance rule were set before scoring.

| Registry patients (`run_cv.py registry`) | 10 fresh folds | 6 patient types |
|---|---|---|
| Public blend | 0.646 | 0.624 |
| Textbook model | 0.648 | 0.620 |
| History model | 0.659 | 0.631 |
| **Current blend** | 0.654 | 0.628 |

The blend beats the public one on 9 of 10 folds and 5 of 6 patient types. That is worth about
+0.003 on the overall score, too little to show reliably at two decimals. The history model
scores higher here but is held to 25%: models led by it scored lower in public, and its feature
ideas were chosen by others on these same patients.

Where the history gain comes from (a one-off check averaging three models on the tuning folds): submission
1's features 0.626, without vitals, ECG and side-effect counts 0.632, plus the 8 textbook features
0.637, all 85 history features 0.650. Visit patterns, gaps between visits, medication counts and
QRS/PR intervals were tried for the registry and did not help.

| Submission | Public score |
|---|---|
| 1. Simple Cox + XGBoost for everyone | 0.71 |
| 2. Five models on disease-history features | 0.70 |
| 3. The same for registry, simple model for trial | 0.70 |
| 4. PCA on history features for registry, half PCA for trial | 0.70 |
| 5. Broad clinical blend | 0.71 |
| 6. Public blend plus our models | 0.71 |
| 7. Public blend on its own (`notebooks/public_blend.ipynb`, not our work) | **0.72** |
| 8. Our registry model, public blend for trial (current) | 0.71 |

Submission 7 is the best on the public board (197th of 3,199 on 23 December 2026, 261st of 3,423 a
day later). It is other people's notebook with nothing changed.

**Submission 8 did better locally but worse in public.** Its trial predictions equal submission
7's, so the drop comes from the registry patients. In a one-off check on random groups of 200
held-out patients (about the size of the public registry share), it scored below submission 7 in
about 18% of them, so one drop could be chance. But submission 3 also changed only the registry
half of submission 1, also added disease-history features, and also dropped. Both drops together
happened in about 2% of such groups, so the local gain from those features is probably overstated.

Submission 6 displays the same 0.71 as submission 5 but scored higher: teams with equal rounded
scores are ordered by their full score, and it moved us from 749th to 537th, past 212 teams that
had not submitted in between.

Validation of submission 6 on fresh folds and held-out patient types (`run_cv.py anchor`):

| | 10 random folds | 6 patient types |
|---|---|---|
| Submission 1 | 0.630 | 0.614 |
| Submission 5 | 0.642 | 0.621 |
| Public blend alone | 0.643 | 0.624 |
| RMST models alone | 0.636 | 0.614 |
| **Submission 6** | 0.643 | 0.624 |

Adding our models helps the public blend by only about 0.001, winning 7 of 10 folds and 4 of 6
patient types, so most of any gain over submission 5 comes from the public blend. These runs
use fewer seeds and bags than the real one. Leaving SurvivalPFN out barely changes the public
blend (rank correlation 0.998).

**Local CV has not predicted the public score.** No trial patients are labelled, public scores
have two decimals and move by about 0.02 by chance, and the public blend's weights were
themselves chosen by looking at public scores.

## What the public notebooks do (survey, 23 December 2026)
- **Models:** most notebooks at 0.72 are copies of one blend: Cox, boosted trees, pairwise
  rankers and "progressed by day h" classifiers. Nothing public explains the single 0.77.
- **Data:** nearly all use only the competition data. Some add models pretrained on synthetic
  data (SurvivalPFN, TabPFN).
- **The two halves:** prvsiyan split public scores with probe submissions and found about 0.76
  on trial and 0.66 on registry patients. Broad models lead on the trial half.
- **Not used here:** pseudo-labelling test patients and outside patient data, because the
  organisers had not answered whether the rules allow them.

## Ways to limit overfitting that were tried
| Method | Held-out | Gap |
|---|---|---|
| Kernel Cox on all 85 features | 0.656 | 0.034 |
| XGBoost AFT on all 85 | 0.644 | 0.093 |
| **PCA, 10 components** | 0.645 | 0.009 |
| **PCA, 20 components** | 0.649 | 0.017 |
| Partial least squares, 2 components | 0.652 | 0.019 |
| Random-subspace bagging | 0.649 | 0.019 |
| Elastic net | 0.642 | 0.038 |
| 17 features chosen from the literature | 0.634 | 0.014 |
| Those 17 plus SVD of the event counts | 0.634 | 0.015 |

From `run_cv.py overfit`, on the tuning folds. Also tried without benefit: the pretrained
SurvivalPFN model, effect directions fixed from published studies, and martingale forests.

## Run it
```
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
# download and unzip the competition data into data/
.venv/Scripts/python src/run_cv.py registry  # current registry model vs the public blend (25 min)
.venv/Scripts/python src/run_cv.py anchor    # submission 6 vs its parts (25 min)
.venv/Scripts/python src/run_cv.py blend     # submission 5 vs its parts
.venv/Scripts/python src/run_cv.py overfit   # compare ways to limit overfitting
.venv/Scripts/python src/run_cv.py final     # PCA vs earlier submissions, fresh folds
.venv/Scripts/python src/run_cv.py shift     # train on one patient type, test on another
.venv/Scripts/python src/build_notebook.py     # writes notebooks/submission.ipynb
```
`tune`, `report` and `nested` rerun the experiments behind the first submission.

## Credits
**Third-party code.** `src/public_blend.py` and `notebooks/public_blend.ipynb` are reused under
the [Apache License 2.0](LICENSES/Apache-2.0.txt), and `notebooks/submission.ipynb` includes a
copy of the first; the rest of this repository is under the MIT licence. The code comes from [Breasts and Hope](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)
by prvsiyan, as packaged in
[How to Hit 0.72 Verified](https://www.kaggle.com/code/dosssi4nzk/how-to-hit-0-72-verified-novartis-survival)
by dosssi4nzk, and re-implements
[Novartis BC V13 Peak 072](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072)
by caoyupeng. Its parts were designed by caoyupeng, kalidenaiarys, Roman M, AlekseiProvorov,
Malyshev Danil and goodpjw2008. Changes are listed at the top of each file. Both notebooks
need SurvivalPFN from
[survivalpfn-v01-offline](https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline).

**Ideas**, with our own code:

- Progression-free-time pseudo-values:
  [Day 100 Risk Set](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set) and
  [Two Clocks](https://www.kaggle.com/code/dxeeeee/novartis-two-clocks-for-survival-ranking)
- The broad panel:
  [Clinical Cox + Domain Ranks](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-72-clinical-cox-7-ranker-blend)
  and Breasts and Hope
- Recency and liver-interaction features: Novartis BC V13 Peak 072

Competition data must not be redistributed, so `data/` and all CSVs are ignored by git.
