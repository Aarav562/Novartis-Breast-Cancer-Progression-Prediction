# Novartis-Breast-Cancer-Progression-Prediction

Ranks advanced breast cancer patients by risk of earlier progression, using data
up to day 99 ([competition](https://www.kaggle.com/competitions/novartis-breastcancer)).

## Current model
A rank average within each study type, using the same recipe for both:

| Weight | Part |
|---|---|
| 40% | Broad clinical panel: ridge Cox, two boosted Cox models and extra trees on 460 features (`src/broad.py`) |
| 20% | Submission 1: ridge Cox plus XGBoost (`src/pipeline.py`) |
| 20% | CatBoost "progressed by day h" classifiers for days 180, 365, 550 and 730 |
| 20% | PCA + Cox on 85 disease-history features (`src/compact.py`) |

The weights were set before scoring and not tuned. History features are capped at 20%
because submissions 2 to 4 leaned on them and scored lower publicly despite better CV.
The author of [Novartis Day 100 Risk Set](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set)
reports the same pattern: with the trial model held fixed, registry models that won local
folds dropped the public score, while the broad panel stayed at 0.71.

| Submission | Registry CV | Public score |
|---|---|---|
| 1. Simple model for everyone | 0.630 | 0.71 |
| 2. Five-model ensemble for everyone | | 0.70 |
| 3. Five-model ensemble for registry, simple model for trial | | 0.70 |
| 4. PCA for registry, half PCA for trial | 0.652 | 0.70 |
| 5. Broad clinical blend (current) | 0.643 | not submitted yet |

CV is 3 x 5-fold on folds not used for tuning (`run_cv.py blend`). The blend beats
submission 1 on all 15 folds and on all 6 held-out patient types. On other folds, submission
2's ensemble scored 0.652 against 0.626 for submission 1.

**Local CV has not predicted the public score.** The history features' ideas came from a public
notebook whose author chose them using these same training patients, no trial patients are
labelled, and public scores have two decimals and move by about 0.02 by chance.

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
.venv/Scripts/python src/run_cv.py blend     # current submission vs its parts
.venv/Scripts/python src/run_cv.py overfit   # compare ways to limit overfitting
.venv/Scripts/python src/run_cv.py final     # PCA vs earlier submissions, fresh folds
.venv/Scripts/python src/run_cv.py shift     # train on one patient type, test on another
.venv/Scripts/python src/build_notebook.py     # writes notebooks/submission.ipynb
```
`tune`, `report` and `nested` rerun the experiments behind the first submission.

## Credits
The code here is our own. Ideas come from these public notebooks and the ones they credit:

- [Novartis Day 100 Risk Set](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set):
  controlled leaderboard comparisons
- [Clinical Cox + Domain Ranks](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks)
  by Kaliden Aiarys and [Breasts and Hope](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)
  by prvsiyan (Apache 2.0): the broad panel
- [Novartis BC V13 Peak 072](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072)
  by caoyupeng (Apache 2.0): recency and liver-interaction features

Competition data must not be redistributed, so `data/` and all CSVs are ignored by git.
