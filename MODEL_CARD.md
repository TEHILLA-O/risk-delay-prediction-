# Model card: PMO delay risk classifier

## Model

| | |
| --- | --- |
| Shipped model | XGBoost classifier, `models/delay_risk_xgb.joblib`, 200 trees, max depth 5, learning rate 0.08 |
| Evaluated alternatives | Logistic regression (scaled), XGBoost tuned with Optuna, majority class baseline |
| Inputs | team size, days to deadline, budget, task complexity (1 to 10), dependency count |
| Output | probability that the project is delayed, plus SHAP contributions per input |
| Training data | 5,000 synthetic projects from `train.py` (seed 42), 80/20 stratified split |
| Fresh test data | 20,000 synthetic projects from the same generator with seed 7, never used for fitting or tuning |

## Intended use

A teaching and portfolio demo of an explainable risk score. It is not a forecast for real projects: every row comes from a formula in `train.py`, so the model can only rediscover that formula.

## Performance (fresh 20,000 rows, run on 24 November 2026, CPU)

| Model | ROC AUC (95% bootstrap CI) | Brier | ECE | Train AUC minus fresh AUC |
| --- | --- | --- | --- | --- |
| Majority class | 0.500 | 0.116 | 0.007 | 0.000 |
| Logistic regression | 0.905 (0.900 to 0.910) | 0.075 | 0.006 | -0.004 |
| XGBoost, shipped settings | 0.886 (0.879 to 0.892) | 0.081 | 0.025 | 0.100 |
| XGBoost, Optuna tuned | 0.900 (0.894 to 0.905) | 0.076 | 0.006 | 0.010 |

The shipped XGBoost overfits: train ROC AUC 0.986 against 0.886 on fresh data. Logistic regression is the best model here because the generator is a logistic formula. Details and every other number are in [docs/EVALUATION.md](docs/EVALUATION.md).

## Known limitations

- Synthetic data only. Budget has no currency.
- Recall for delayed projects is low at the 0.5 threshold (F1 about 0.50 on fresh data), and drops to 0 for projects with more than 120 days to deadline, where only 1.4% are delayed.
- The shipped model's probabilities are less well calibrated than the alternatives (ECE 0.025 vs 0.006).
- No fairness analysis is possible: the data has no people or protected attributes.

## Recommendation

Replace the shipped model with the tuned XGBoost (same API and SHAP path) or logistic regression. That has not been done yet, so the app still serves the shipped model.
