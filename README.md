# Novartis-Breast-Cancer-Progression-Prediction

Ranks advanced breast cancer patients by risk of earlier progression, using data
up to day 99 ([competition](https://www.kaggle.com/competitions/novartis-breastcancer)).

The submission is a rank average, within each study type, of a ridge Cox model
(half the weight) and two XGBoost survival models, Cox and AFT (a quarter each).

```
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
# download and unzip the competition data into data/
.venv/Scripts/python src/run_cv.py tune      # hyper-parameter grid
.venv/Scripts/python src/run_cv.py report    # 10 x 5-fold event-stratified CV
.venv/Scripts/python src/run_cv.py nested    # CV with tuning inside each fold
.venv/Scripts/python src/build_notebook.py   # writes notebooks/submission.ipynb
```

Competition data must not be redistributed, so `data/` and all CSVs are ignored by git.
