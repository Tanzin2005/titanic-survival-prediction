# Titanic - Machine Learning from Disaster

An end-to-end binary classification pipeline predicting passenger survival on the
[Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic), covering EDA,
feature engineering, model selection, and hyperparameter tuning.

## Overview

- **Task:** predict whether a passenger survived the Titanic disaster given demographic
  and ticket information.
- **Dataset:** 891 labeled training passengers, 418 unlabeled test passengers.
- **Best model:** Random Forest, tuned via `GridSearchCV`.
- **Result:** 83% accuracy on a held-out validation split; 78% on the Kaggle public
  leaderboard.

## Approach

1. **Preprocessing pipeline** — built with `sklearn.compose.make_column_transformer`:
   - Numeric features: median imputation + `StandardScaler`
   - Categorical features: most-frequent imputation + `OneHotEncoder`

2. **Feature engineering:**
   - `Title` — extracted from the `Name` field via regex (Mr/Mrs/Miss/Master/Rare),
     with rare/noisy titles (Dr, Rev, Col, Major, etc.) consolidated into a single
     `Rare` category
   - `FamilySize` — derived from `SibSp` + `Parch` + 1
   - `IsAlone` — binary flag for solo travelers

3. **Model selection:**
   - Baseline: Logistic Regression (80% test accuracy, 79.6% mean 10-fold CV)
   - Random Forest outperformed the baseline; tuned over `n_estimators`, `max_depth`,
     and `min_samples_split` via `GridSearchCV` (two rounds of narrowing search space)
   - Final tuned Random Forest reached 83% test accuracy after adding the engineered
     features (`Title`, `FamilySize`, `IsAlone`)

4. **Submission:** predictions generated on the official Kaggle test set and formatted
   for leaderboard submission.

## Tech stack

Python, pandas, scikit-learn (`Pipeline`, `ColumnTransformer`, `RandomForestClassifier`,
`GridSearchCV`, `cross_val_score`)

## Files

- `eda_exploration.ipynb` — initial exploratory data analysis: distributions, missing
  values, correlation with `Survived`, and early manual preprocessing experiments
- `titanic_survival_prediction.ipynb` — final pipeline: preprocessing → feature
  engineering → model training/tuning → submission generation

## Data

This repo does not include the raw dataset. Download `train.csv` and `test.csv` from the
[Kaggle Titanic competition page](https://www.kaggle.com/competitions/titanic/data) and
place them in the same directory as the notebooks before running.

## Possible next steps

- Try gradient boosting (XGBoost/LightGBM) for comparison
- Explore additional engineered features (deck from `Cabin`, ticket group size)
- Ensemble multiple models
