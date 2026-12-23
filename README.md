# Novartis-Breast-Cancer-Progression-Prediction

Ranks advanced breast cancer patients by risk of earlier progression, using data
up to day 99 ([competition](https://www.kaggle.com/competitions/novartis-breastcancer)).

## Current model
A rank average within each study type, using the same recipe for both:

| Weight | Part |
|---|---|
| 60% | The public seven-model blend that scored 0.72 (`src/public_blend.py`, **third-party code**, see Credits) |
| 20% | Our submission 5: broad clinical panel, Cox + XGBoost, "progressed by day h" classifiers, PCA + Cox |
| 20% | Our models of progression-free time (`src/pseudo.py`): ridge, extra trees, boosted trees and SVR, trained on jackknife pseudo-values so censored patients count too |

The weights were set before scoring and not tuned.

| Submission | Public score |
|---|---|
| 1. Simple Cox + XGBoost for everyone | 0.71 |
| 2. Five models on disease-history features | 0.70 |
| 3. The same for registry, simple model for trial | 0.70 |
| 4. PCA on history features for registry, half PCA for trial | 0.70 |
| 5. Broad clinical blend | 0.71 |
| 6. Public blend plus our models (current) | 0.71 |
| 7. Public blend on its own (`notebooks/public_blend.ipynb`, not our work) | **0.72** |

Submission 7 is the best on the public board (197th of 3,199 on 23 December 2026). It is other
people's notebook with nothing changed, so submission 6 is the best that includes our own models.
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
.venv/Scripts/python src/run_cv.py anchor    # current submission vs its parts (25 min)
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
Malyshev Danil and goodpjw2008. Changes are listed at the top of each file. The notebook also
needs SurvivalPFN from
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
