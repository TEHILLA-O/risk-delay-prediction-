"""Full evaluation of the delay risk model.

    python -m evaluation.run_all --trials 60 --out reports/evaluation

Covers data validation, baselines, Optuna tuning with nested cross validation,
overfitting checks, calibration, explainability, error slices and significance
tests. Every number written to ``--out`` comes from this script.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
import pandera.errors  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from config import FEATURE_COLUMNS  # noqa: E402
from evaluation.validation import validate  # noqa: E402
from train import generate_synthetic_projects  # noqa: E402

SEED = 42
FEATURES = list(FEATURE_COLUMNS)
SHIPPED_PARAMS = dict(
    n_estimators=200, max_depth=5, learning_rate=0.08, subsample=0.9,
    colsample_bytree=0.9, reg_lambda=1.0,
)
# Coefficients of the generator in train.py, used as ground truth for explanations.
TRUE_COEF = {"team_size": -0.12, "deadline_days": -0.04, "budget": -1.5e-6,
             "task_complexity": 0.35, "dependencies_count": 0.08}


def xgb(**params) -> XGBClassifier:
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                         random_state=SEED, n_jobs=2, **params)


def ece(y, p, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def scores(y, p) -> dict:
    yhat = (p >= 0.5).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "brier": brier_score_loss(y, p),
            "ece": ece(y, p), "accuracy": accuracy_score(y, yhat), "f1": f1_score(y, yhat, zero_division=0)}


def bootstrap_auc(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def paired_auc_diff(y, pa_, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], pa_[i]) - roc_auc_score(y[i], pb[i]))
    return {"diff": float(roc_auc_score(y, pa_) - roc_auc_score(y, pb)),
            "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def mcnemar(y, pa_, pb):
    a = (pa_ >= 0.5) == y
    b = (pb >= 0.5) == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10,
            "p_value": float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}


def search_space(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 600, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
    }


def tune(X, y, trials: int, seed: int, folds: int = 5):
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)

    def objective(trial):
        return cross_val_score(xgb(**search_space(trial)), X, y, cv=cv, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--nested-trials", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("reports/evaluation"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    report: dict = {"hardware": {"device": "cpu", "machine": platform.machine(),
                                 "python": platform.python_version(), "xgboost": xgboost.__version__,
                                 "scikit_learn": sklearn.__version__, "optuna": optuna.__version__}}

    # ---- 1. data and validation -------------------------------------------------
    dev = generate_synthetic_projects(5000, SEED)  # same rows train.py uses
    fresh = generate_synthetic_projects(20000, 7)  # independent draw, never used for fitting
    validate(dev), validate(fresh)
    broken = dev.head(200).copy()
    broken.loc[0, "team_size"] = -3
    broken.loc[1, "delay_risk"] = 2
    broken.loc[2, "budget"] = np.nan
    broken["leaked_actual_delay_days"] = 1.0
    try:
        validate(broken)
        caught = []
    except pandera.errors.SchemaErrors as err:
        caught = sorted(set(err.failure_cases["check"].astype(str)))
    report["data_validation"] = {"dev_rows": len(dev), "fresh_test_rows": len(fresh),
                                 "dev_positive_rate": float(dev.delay_risk.mean()),
                                 "fresh_positive_rate": float(fresh.delay_risk.mean()),
                                 "clean_frames_passed": True,
                                 "corrupted_frame_failures_caught": caught}

    X, y = dev[FEATURES], dev["delay_risk"].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_fr, y_fr = fresh[FEATURES], fresh["delay_risk"].to_numpy()

    # ---- 2. Optuna tuning on the training split only ---------------------------
    study = tune(X_tr, y_tr, args.trials, SEED)
    trials_df = study.trials_dataframe()[["number", "value", *[c for c in study.trials_dataframe() if c.startswith("params_")]]]
    trials_df.to_csv(out / "optuna_trials.csv", index=False)
    best = study.best_params
    report["tuning"] = {"trials": args.trials, "cv": "5 fold stratified on the 4,000 row training split",
                        "best_cv_roc_auc": study.best_value, "best_params": best,
                        "shipped_params_cv_roc_auc": float(cross_val_score(
                            xgb(**SHIPPED_PARAMS), X_tr, y_tr,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc").mean())}

    # ---- 3. nested CV: honest estimate of the tuning procedure -----------------
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    nested, non_nested_best = [], []
    for k, (a, b) in enumerate(outer.split(X, y)):
        s = tune(X.iloc[a], y[a], args.nested_trials, SEED + k, folds=3)
        m = xgb(**s.best_params).fit(X.iloc[a], y[a])
        nested.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
        non_nested_best.append(s.best_value)
    report["nested_cv"] = {"outer_folds": 5, "inner": f"3 fold, {args.nested_trials} Optuna trials",
                           "outer_roc_auc": nested, "outer_mean": float(np.mean(nested)),
                           "outer_std": float(np.std(nested, ddof=1)),
                           "inner_best_mean": float(np.mean(non_nested_best)),
                           "optimism": float(np.mean(non_nested_best) - np.mean(nested))}

    # ---- 4. models, baselines and significance ---------------------------------
    models = {
        "majority_class": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "xgboost_shipped": xgb(**SHIPPED_PARAMS),
        "xgboost_tuned": xgb(**best),
    }
    preds, table = {}, {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p_tr = m.predict_proba(X_tr)[:, 1]
        p_te = m.predict_proba(X_te)[:, 1]
        p_fr = m.predict_proba(X_fr)[:, 1]
        preds[name] = (p_te, p_fr)
        table[name] = {"train": scores(y_tr, p_tr), "holdout_1000": scores(y_te, p_te),
                       "fresh_20000": scores(y_fr, p_fr),
                       "fresh_auc_95ci": bootstrap_auc(y_fr, p_fr) if name != "majority_class" else None}
        table[name]["train_minus_fresh_auc"] = table[name]["train"]["roc_auc"] - table[name]["fresh_20000"]["roc_auc"]
    report["models"] = table
    pairs = [("xgboost_tuned", "xgboost_shipped"), ("logistic_regression", "xgboost_shipped"),
             ("logistic_regression", "xgboost_tuned")]
    report["significance_fresh_20000"] = {
        f"{a}_vs_{b}": {"auc": paired_auc_diff(y_fr, preds[a][1], preds[b][1]),
                        "mcnemar_accuracy": mcnemar(y_fr, preds[a][1], preds[b][1])}
        for a, b in pairs}

    # ---- 5. overfitting: learning curves, early stopping, regularisation -------
    sizes = np.array([0.05, 0.1, 0.2, 0.4, 0.7, 1.0])
    lc = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, name in zip(axes, ["logistic_regression", "xgboost_shipped", "xgboost_tuned"]):
        n, tr, va = learning_curve(models[name], X_tr, y_tr, train_sizes=sizes,
                                   cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                   scoring="roc_auc", n_jobs=1)
        lc[name] = {"train_sizes": n.tolist(), "train_auc": tr.mean(1).tolist(), "val_auc": va.mean(1).tolist(),
                    "gap_at_full_size": float(tr.mean(1)[-1] - va.mean(1)[-1])}
        ax.plot(n, tr.mean(1), "o-", label="train")
        ax.plot(n, va.mean(1), "s-", label="cross validation")
        ax.fill_between(n, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.2)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("training rows")
    axes[0].set_ylabel("ROC AUC")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=120)
    plt.close(fig)
    report["learning_curves"] = lc

    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, random_state=SEED, stratify=y_tr)
    es = XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=SEED, n_jobs=2,
                       n_estimators=2000, max_depth=6, learning_rate=0.05, early_stopping_rounds=50)
    es.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_val, y_val)], verbose=False)
    hist = es.evals_result()
    full = xgb(n_estimators=2000, max_depth=6, learning_rate=0.05).fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_val, y_val)], verbose=False)
    hist_full = full.evals_result()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist_full["validation_0"]["logloss"], label="train log loss")
    ax.plot(hist_full["validation_1"]["logloss"], label="validation log loss")
    ax.axvline(es.best_iteration, color="grey", ls="--", label=f"early stop best round {es.best_iteration}")
    ax.set_xlabel("boosting round")
    ax.set_ylabel("log loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "early_stopping.png", dpi=120)
    plt.close(fig)
    report["early_stopping"] = {
        "config": "max_depth 6, learning_rate 0.05, up to 2000 rounds, patience 50 on a 800 row validation split",
        "best_round": int(es.best_iteration),
        "val_logloss_at_best": float(hist["validation_1"]["logloss"][es.best_iteration]),
        "val_logloss_at_2000": float(hist_full["validation_1"]["logloss"][-1]),
        "train_logloss_at_2000": float(hist_full["validation_0"]["logloss"][-1]),
        "fresh_auc_early_stopped": float(roc_auc_score(y_fr, es.predict_proba(X_fr)[:, 1])),
        "fresh_auc_2000_rounds": float(roc_auc_score(y_fr, full.predict_proba(X_fr)[:, 1])),
    }

    reg = []
    for depth in [2, 4, 6, 8]:
        for lam in [0.0, 1.0, 10.0, 100.0]:
            m = xgb(n_estimators=300, max_depth=depth, learning_rate=0.05, reg_lambda=lam).fit(X_tr, y_tr)
            tr_auc = roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])
            fr_auc = roc_auc_score(y_fr, m.predict_proba(X_fr)[:, 1])
            reg.append({"max_depth": depth, "reg_lambda": lam, "train_auc": tr_auc, "fresh_auc": fr_auc,
                        "gap": tr_auc - fr_auc})
    pd.DataFrame(reg).to_csv(out / "regularisation_grid.csv", index=False)
    report["regularisation_grid"] = reg

    # ---- 6. calibration ---------------------------------------------------------
    cal = {}
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    variants = {"uncalibrated": models["xgboost_shipped"],
                "platt": CalibratedClassifierCV(xgb(**SHIPPED_PARAMS), method="sigmoid", cv=5),
                "isotonic": CalibratedClassifierCV(xgb(**SHIPPED_PARAMS), method="isotonic", cv=5)}
    for name, m in variants.items():
        if name != "uncalibrated":
            m.fit(X_tr, y_tr)
        p = m.predict_proba(X_fr)[:, 1]
        cal[name] = {k: scores(y_fr, p)[k] for k in ("brier", "ece", "log_loss", "roc_auc")}
        edges = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ys = [y_fr[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ax.plot(xs, ys, "o-", label=f"{name} (ECE {cal[name]['ece']:.3f})")
    ax.set_xlabel("mean predicted delay risk")
    ax.set_ylabel("observed delay rate")
    ax.set_title("Reliability on 20,000 fresh projects")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "reliability_diagram.png", dpi=120)
    plt.close(fig)
    report["calibration_fresh_20000"] = cal

    # ---- 7. explainability vs known ground truth -------------------------------
    tuned = models["xgboost_tuned"]
    perm = permutation_importance(tuned, X_fr.iloc[:5000], y_fr[:5000], scoring="roc_auc",
                                  n_repeats=10, random_state=SEED)
    explainer = shap.Explainer(lambda d: tuned.predict_proba(pd.DataFrame(d, columns=FEATURES))[:, 1],
                               X_tr.sample(100, random_state=SEED))
    sv = explainer(X_fr.iloc[:1000])
    mean_abs = np.abs(sv.values).mean(0)
    truth = {f: abs(TRUE_COEF[f]) * float(dev[f].std()) for f in FEATURES}
    report["explainability"] = {
        "permutation_importance_auc_drop": {f: {"mean": float(perm.importances_mean[i]), "std": float(perm.importances_std[i])}
                                            for i, f in enumerate(FEATURES)},
        "mean_abs_shap_probability": {f: float(mean_abs[i]) for i, f in enumerate(FEATURES)},
        "ground_truth_abs_coef_times_std": truth,
        "rank_shap": [FEATURES[i] for i in np.argsort(-mean_abs)],
        "rank_permutation": [FEATURES[i] for i in np.argsort(-perm.importances_mean)],
        "rank_ground_truth": sorted(FEATURES, key=lambda f: -truth[f]),
    }
    fig, ax = plt.subplots(figsize=(7, 3.6))
    pos = np.arange(len(FEATURES))
    norm = lambda v: np.array(v) / np.sum(v)  # noqa: E731
    ax.barh(pos - 0.25, norm([truth[f] for f in FEATURES]), 0.25, label="ground truth |coef| x std")
    ax.barh(pos, norm(mean_abs), 0.25, label="mean |SHAP|")
    ax.barh(pos + 0.25, norm(np.clip(perm.importances_mean, 0, None)), 0.25, label="permutation AUC drop")
    ax.set_yticks(pos, FEATURES)
    ax.set_xlabel("share of total importance")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=120)
    plt.close(fig)

    # ---- 8. error analysis by slice ---------------------------------------------
    p_fr = preds["xgboost_tuned"][1]
    sl = []
    frame = fresh.assign(p=p_fr, correct=((p_fr >= 0.5) == y_fr))
    buckets = {"deadline_days": [0, 30, 60, 120, 180], "team_size": [0, 5, 10, 15, 25],
               "task_complexity": [0, 3, 5, 7, 10], "dependencies_count": [-1, 5, 10, 20, 30]}
    for col, edges in buckets.items():
        for name, g in frame.groupby(pd.cut(frame[col], edges), observed=True):
            sl.append({"feature": col, "bucket": str(name), "rows": len(g),
                       "positive_rate": float(g.delay_risk.mean()), "accuracy": float(g.correct.mean()),
                       "roc_auc": float(roc_auc_score(g.delay_risk, g.p)) if g.delay_risk.nunique() == 2 else None,
                       "recall_delayed": float(((g.p >= 0.5) & (g.delay_risk == 1)).sum() / max(1, g.delay_risk.sum()))})
    pd.DataFrame(sl).to_csv(out / "error_slices.csv", index=False)
    report["error_slices"] = sl

    report["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({"tuning": report["tuning"], "nested_cv": report["nested_cv"],
                      "fresh_auc": {k: v["fresh_20000"]["roc_auc"] for k, v in table.items()},
                      "runtime": report["runtime_seconds"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
