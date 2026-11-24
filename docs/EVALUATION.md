# Evaluation of the delay risk model

Everything here was produced by one command on 24 November 2026 on a CPU only Linux machine (Python 3.12.15, XGBoost 3.4.1, scikit-learn 1.9.1, Optuna 5.1.0). It took 434 seconds.

```bash
pip install -r requirements-dev.txt
python -m evaluation.run_all --trials 60 --nested-trials 20 --out reports/evaluation
```

Raw outputs: [evaluation.json](../reports/evaluation/evaluation.json), [optuna_trials.csv](../reports/evaluation/optuna_trials.csv), [regularisation_grid.csv](../reports/evaluation/regularisation_grid.csv), [error_slices.csv](../reports/evaluation/error_slices.csv). Model card: [MODEL_CARD.md](../MODEL_CARD.md).

The data is synthetic (see the README). That has one advantage: the true formula is known, so the explanations can be checked against it.

## 1. Data validation

`evaluation/validation.py` defines a pandera contract: value ranges for each input, no missing values, a 0 or 1 label, no duplicate rows, both classes present and no unexpected columns. The 5,000 training rows and 20,000 fresh rows pass. A deliberately broken frame (negative team size, label 2, missing budget, an extra outcome column that would leak the label) was rejected with these failures: `both classes must be present`, `column_in_schema`, `in_range(1, 500)`, `isin([0, 1])`, `not_nullable`.

## 2. Hyperparameter search and nested cross validation

Optuna (TPE sampler, seed 42) searched 8 XGBoost parameters for 60 trials with 5 fold stratified CV on the 4,000 training rows only. Best CV ROC AUC 0.8972, against 0.8812 for the shipped settings. The best trial chose depth 1 trees, 126 of them, learning rate 0.238 and min child weight 15.8, which is close to an additive model.

To check the tuning itself is not overfitting the CV score, the whole search was repeated inside 5 outer folds (3 inner folds, 20 trials each). Outer ROC AUC 0.8924 ± 0.0054; mean inner best 0.8897, so the optimism was -0.0027 (none detected at this data size).

## 3. Baselines and significance (fresh 20,000 rows)

| Model | Train ROC AUC | Holdout ROC AUC (1,000) | Fresh ROC AUC (95% CI) | Fresh Brier | Fresh accuracy | Fresh F1 |
| --- | --- | --- | --- | --- | --- | --- |
| majority class | 0.500 | 0.500 | 0.500 | 0.116 | 0.867 | 0.000 |
| logistic regression | 0.902 | 0.885 | 0.905 (0.900 to 0.910) | 0.075 | 0.894 | 0.511 |
| xgboost shipped | 0.986 | 0.851 | 0.886 (0.879 to 0.892) | 0.081 | 0.888 | 0.496 |
| xgboost tuned | 0.910 | 0.878 | 0.900 (0.894 to 0.905) | 0.076 | 0.894 | 0.500 |

Paired comparisons on the same 20,000 rows (1,000 bootstrap resamples for AUC, exact McNemar test on correct/incorrect at threshold 0.5):

| Comparison | AUC difference (95% CI) | McNemar discordant pairs | McNemar p |
| --- | --- | --- | --- |
| xgboost tuned vs xgboost shipped | +0.0143 (+0.0119 to +0.0172) | 385 vs 270 | 8e-06 |
| logistic regression vs xgboost shipped | +0.0197 (+0.0170 to +0.0228) | 432 vs 305 | 3.3e-06 |
| logistic regression vs xgboost tuned | +0.0054 (+0.0039 to +0.0070) | 208 vs 196 | 0.58 |

Tuning gave a real improvement over the shipped settings, but logistic regression is still slightly better on ranking (AUC). On accuracy, logistic regression and the tuned XGBoost are not distinguishable (McNemar p 0.58).

## 4. Overfitting checks

![learning curves](../reports/evaluation/learning_curves.png)

Train minus cross validation ROC AUC at the full training size: logistic regression 0.000, shipped XGBoost 0.110, tuned XGBoost 0.014. The shipped model memorises the training set. The tuned model scores 0.5 at 160 rows because its minimum child weight blocks every split on so few positives.

![early stopping](../reports/evaluation/early_stopping.png)

Early stopping (max_depth 6, learning_rate 0.05, up to 2000 rounds, patience 50 on a 800 row validation split): best round 91 with validation log loss 0.265. Training on to 2,000 rounds pushed train log loss to 0.013 while validation log loss rose to 0.381. Fresh ROC AUC: 0.887 with early stopping, 0.862 without.

Regularisation grid (300 trees, learning rate 0.05):

| max depth | L2 lambda | Train AUC | Fresh AUC | Gap |
| --- | --- | --- | --- | --- |
| 2 | 0 | 0.926 | 0.897 | 0.029 |
| 2 | 1 | 0.924 | 0.897 | 0.027 |
| 2 | 10 | 0.919 | 0.899 | 0.020 |
| 2 | 100 | 0.913 | 0.897 | 0.016 |
| 4 | 0 | 0.968 | 0.887 | 0.081 |
| 4 | 1 | 0.964 | 0.890 | 0.073 |
| 4 | 10 | 0.944 | 0.895 | 0.049 |
| 4 | 100 | 0.927 | 0.896 | 0.031 |
| 6 | 0 | 0.998 | 0.878 | 0.120 |
| 6 | 1 | 0.993 | 0.883 | 0.110 |
| 6 | 10 | 0.972 | 0.890 | 0.082 |
| 6 | 100 | 0.938 | 0.894 | 0.044 |
| 8 | 0 | 1.000 | 0.875 | 0.125 |
| 8 | 1 | 1.000 | 0.878 | 0.122 |
| 8 | 10 | 0.991 | 0.886 | 0.105 |
| 8 | 100 | 0.943 | 0.894 | 0.049 |

Deeper trees widen the gap; stronger L2 narrows it and recovers most of the fresh AUC.

## 5. Calibration

![reliability](../reports/evaluation/reliability_diagram.png)

| Shipped XGBoost | Brier | ECE | Log loss | ROC AUC |
| --- | --- | --- | --- | --- |
| uncalibrated | 0.0812 | 0.0254 | 0.2675 | 0.8857 |
| platt | 0.0817 | 0.0340 | 0.2781 | 0.8893 |
| isotonic | 0.0792 | 0.0095 | 0.2585 | 0.8888 |

Isotonic calibration (5 fold, fitted on training data only) cut ECE from 0.025 to 0.010. Platt scaling made calibration worse here (ECE 0.034), because the miscalibration is not the sigmoid shape Platt assumes.

## 6. Explainability checked against the true formula

![importance](../reports/evaluation/feature_importance.png)

Ground truth importance is |coefficient| × standard deviation from the generator. Ranking by mean |SHAP|: deadline_days, budget, task_complexity, team_size, dependencies_count. By permutation importance (ROC AUC drop, 10 repeats): deadline_days, budget, task_complexity, team_size, dependencies_count. Ground truth: deadline_days, task_complexity, budget, team_size, dependencies_count. All three agree that days to deadline dominates. SHAP and permutation both rank budget second, while the formula puts task complexity slightly ahead of budget.

## 7. Error analysis by slice (tuned XGBoost, fresh data)

| Slice | Rows | Delay rate | Accuracy | ROC AUC | Recall (delayed) |
| --- | --- | --- | --- | --- | --- |
| deadline_days (0, 30] | 2927 | 0.401 | 0.723 | 0.794 | 0.568 |
| deadline_days (30, 60] | 3397 | 0.239 | 0.808 | 0.818 | 0.424 |
| deadline_days (60, 120] | 6817 | 0.085 | 0.917 | 0.840 | 0.090 |
| deadline_days (120, 180] | 6859 | 0.014 | 0.986 | 0.878 | 0.000 |
| team_size (0, 5] | 3488 | 0.210 | 0.848 | 0.883 | 0.456 |
| team_size (5, 10] | 4435 | 0.170 | 0.868 | 0.893 | 0.473 |
| team_size (10, 15] | 4207 | 0.128 | 0.890 | 0.892 | 0.356 |
| team_size (15, 25] | 7870 | 0.082 | 0.930 | 0.904 | 0.283 |
| task_complexity (0, 3] | 4492 | 0.062 | 0.942 | 0.909 | 0.122 |
| task_complexity (3, 5] | 4523 | 0.098 | 0.912 | 0.886 | 0.223 |
| task_complexity (5, 7] | 4394 | 0.130 | 0.892 | 0.896 | 0.427 |
| task_complexity (7, 10] | 6591 | 0.208 | 0.849 | 0.886 | 0.500 |
| dependencies_count (-1, 5] | 3952 | 0.076 | 0.929 | 0.917 | 0.281 |
| dependencies_count (5, 10] | 3381 | 0.106 | 0.906 | 0.903 | 0.268 |
| dependencies_count (10, 20] | 6704 | 0.125 | 0.892 | 0.890 | 0.331 |
| dependencies_count (20, 30] | 5963 | 0.196 | 0.864 | 0.889 | 0.518 |

High accuracy on long deadline projects is mostly the low base rate: the model catches none of the delayed projects with more than 120 days to go. Short deadline projects are where it is least accurate.

## 8. Not covered

- Fairness: the data has no people or protected attributes, so there is nothing to audit.
- Time based splits: the synthetic rows have no dates. A leakage guard exists in the data contract (unexpected columns are rejected).
- The app still serves the shipped model.
