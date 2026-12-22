# Novartis-Breast-Cancer-Progression-Prediction

Ranks advanced breast cancer patients by risk of earlier progression, using data
up to day 99 ([competition](https://www.kaggle.com/competitions/novartis-breastcancer)).

## Current model
Each study type gets its own model, because the score never compares patients across types.

**Registry patients** get a rank average of two halves with equal weights, using the
85 disease-history features in `src/history_features.py`:

- **Linear:** a Cox model with a degree-2 kernel (interactions) and a pairwise ranker
- **Trees:** CatBoost "progressed by day h" classifiers, XGBoost AFT and XGBoost Cox

**Trial patients** get the first submission's simpler model: ridge Cox (half the weight)
plus XGBoost Cox and AFT, using the features in `src/pipeline.py`.

| Submission | 6 x 5-fold CV (registry only) | Public score |
|---|---|---|
| 1. Simple model for everyone | 0.632 | 0.71 |
| 2. Disease-history ensemble for everyone | 0.656 | 0.70 |
| 3. Split by study type (current) | 0.656 for registry | 0.70 |

**The first submission is still the best on the public board.** Submissions 1 and 3 give trial
patients identical predictions, so the drop from 0.71 to 0.70 comes from the registry patients:
the disease-history ensemble did worse on them publicly despite its better CV.

There are no labelled trial patients, so nothing here validates the trial half of the score.
The CV gain is also likely optimistic: the feature ideas come from a public notebook whose
author chose them using the same training patients.

Tried and dropped because they did not improve the blend: the pretrained SurvivalPFN
model, limiting effect directions to those in published studies, martingale-residual
forests, and vital-sign, ECG and safety features.

## Run it
```
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
# download and unzip the competition data into data/
.venv/Scripts/python src/run_cv.py v2        # registry ensemble vs first submission
.venv/Scripts/python src/run_cv.py shift     # train on one patient type, test on another
.venv/Scripts/python src/build_notebook.py   # writes notebooks/submission.ipynb
```
`tune`, `report` and `nested` rerun the experiments behind the first submission.

## Credits
Recency and liver-interaction feature ideas:
[Novartis BC V13 Peak 072](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072)
by caoyupeng (Apache 2.0) and the public notebooks it credits. The code here is our own.

Competition data must not be redistributed, so `data/` and all CSVs are ignored by git.
