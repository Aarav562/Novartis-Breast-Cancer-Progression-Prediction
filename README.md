# Novartis-Breast-Cancer-Progression-Prediction

Ranks advanced breast cancer patients by risk of earlier progression, using data
up to day 99 ([competition](https://www.kaggle.com/competitions/novartis-breastcancer)).

## Current model
Each study type gets its own model, because the score never compares patients across types.

- **Registry patients:** the 85 disease-history features are compressed with PCA, then a Cox
  model is fitted on the components. The 10- and 20-component versions are averaged.
- **Trial patients:** that PCA model, averaged by rank with the first submission's simpler
  model (ridge Cox plus XGBoost). No trial patients are labelled, so this half is a hedge.

| Submission | Registry CV | Overfitting gap | Public score |
|---|---|---|---|
| 1. Simple model for everyone | 0.626 | 0.064 | 0.71 |
| 2. Five-model ensemble for everyone | 0.652 | 0.064 | 0.70 |
| 3. Five-model ensemble for registry, simple model for trial | 0.652 | 0.064 | 0.70 |
| 4. PCA for registry, half PCA for trial (current) | 0.650 | 0.015 | 0.70 |

CV is 6 x 5-fold on folds that were not used for tuning. The gap is the training score minus the
held-out score. Submissions 1 and 3 give trial patients identical predictions, so the drop
to 0.70 came from the registry patients, despite the better CV.

**The first submission is still the best on the public board.** PCA narrowed the gap without
raising the public score, so overfitting inside the model was not the main problem. What
submissions 2 to 4 share is the disease-history features, whose ideas come from a public
notebook whose author chose them using these same training patients. Public scores have only
two decimals and move by about 0.02 by chance, so this is a likely cause, not a proven one.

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
.venv/Scripts/python src/run_cv.py overfit   # compare ways to limit overfitting
.venv/Scripts/python src/run_cv.py final     # PCA vs earlier submissions, fresh folds
.venv/Scripts/python src/run_cv.py shift     # train on one patient type, test on another
.venv/Scripts/python src/build_notebook.py     # writes notebooks/submission.ipynb
```
`tune`, `report` and `nested` rerun the experiments behind the first submission.

## Credits
Recency and liver-interaction feature ideas:
[Novartis BC V13 Peak 072](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072)
by caoyupeng (Apache 2.0) and the public notebooks it credits. The code here is our own.

Competition data must not be redistributed, so `data/` and all CSVs are ignored by git.
