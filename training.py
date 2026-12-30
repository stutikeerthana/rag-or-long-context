"""
Shared training utilities: data split, candidate models, cross-validated model
selection with hyper-parameter tuning, and decision-threshold tuning.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from features import FEATURE_NAMES

warnings.filterwarnings("ignore")
SEED = config.RANDOM_SEED
N_FOLDS = 5

# Simpler models first: on a tie, the simpler (more explainable) model wins.
MODEL_ORDER = ["Decision Tree", "Logistic Regression", "Random Forest", "MLP"]


def X_of(df: pd.DataFrame, features=FEATURE_NAMES) -> np.ndarray:
    missing = [f for f in features if f not in df["features"].iloc[0]]
    if missing:
        raise SystemExit(f"Features {missing[:3]}... missing from the data. "
                         "Run 1b_recompute_features.py first.")
    return np.array([[f[n] for n in features] for f in df["features"]], dtype=float)


def split_by_paper(df: pd.DataFrame):
    """60/20/20 train/val/test, grouped by paper (no paper in two parts)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    trval_idx, test_idx = next(gss.split(df, groups=df["paper_id"]))
    trval = df.iloc[trval_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, val_idx = next(gss2.split(trval, groups=trval["paper_id"]))
    return trval.iloc[tr_idx], trval.iloc[val_idx], df.iloc[test_idx]


def save_split(tr, va, te):
    json.dump({"train": sorted(tr.paper_id.unique()), "val": sorted(va.paper_id.unique()),
               "test": sorted(te.paper_id.unique())},
              open(config.DATA_DIR / "split.json", "w"), indent=1)


def load_split(df):
    s = json.load(open(config.DATA_DIR / "split.json"))
    return (df[df.paper_id.isin(s["train"])], df[df.paper_id.isin(s["val"])],
            df[df.paper_id.isin(s["test"])])


def model_grid():
    """(estimator, hyper-parameter grid) for each candidate model."""
    return {
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [3, 5, 10]}),
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(
                class_weight="balanced", max_iter=3000, random_state=SEED)),
            {"logisticregression__C": [0.03, 0.1, 0.3, 1, 3, 10]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1),
            {"max_depth": [3, 5, 8], "min_samples_leaf": [2, 5]}),
        "MLP": (
            make_pipeline(StandardScaler(), MLPClassifier(max_iter=2000, random_state=SEED)),
            {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)],
             "mlpclassifier__alpha": [1e-3, 1e-2, 1e-1]}),
    }


def cv_splitter(y, groups):
    n = min(N_FOLDS, len(set(groups)))
    n = min(n, int(np.bincount(y).min())) if len(set(y)) > 1 else n
    return StratifiedGroupKFold(n_splits=max(2, n), shuffle=True, random_state=SEED)


def tune_threshold(y, p):
    """Probability threshold that maximises macro-F1 on out-of-fold predictions."""
    best_t, best_s = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 33):
        s = f1_score(y, (p >= t).astype(int), average="macro", zero_division=0)
        if s > best_s + 1e-9:
            best_t, best_s = float(t), float(s)
    return best_t, best_s


def fit_with_cv(name, X, y, groups, params=None):
    """Tune a model with grouped, stratified 5-fold cross-validation.

    1. Grid search picks the hyper-parameters with the best mean macro-F1.
    2. With those, each fold's model predicts its held-out papers ->
       out-of-fold (OOF) probabilities for every training question.
    3. The decision threshold is tuned on the OOF probabilities.
    4. The model is refit on all the data given.
    """
    est, grid = model_grid()[name]
    cv = cv_splitter(y, groups)
    if params is None:
        gs = GridSearchCV(est, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(X, y, groups=groups)
        params = gs.best_params_
    best = clone(est).set_params(**params)

    oof, fold_scores = np.zeros(len(y)), []
    for tr, te in cv.split(X, y, groups):
        if len(set(y[tr])) < 2:
            oof[te] = y[tr][0]
            continue
        m = clone(best).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        fold_scores.append(f1_score(y[te], m.predict(X[te]), average="macro",
                                    zero_division=0))
    threshold, oof_f1 = tune_threshold(y, oof)
    final = clone(best).fit(X, y)
    return {"name": name, "model": final, "params": params,
            "cv_mean": float(np.mean(fold_scores)), "cv_std": float(np.std(fold_scores)),
            "threshold": threshold, "oof_macro_f1_tuned": oof_f1, "oof_proba": oof}


def select_best(results: list[dict]) -> dict:
    """Highest CV macro-F1; ties (within 0.005) go to the simpler model."""
    top = max(r["cv_mean"] for r in results)
    tied = [r for r in results if r["cv_mean"] >= top - 0.005]
    return sorted(tied, key=lambda r: MODEL_ORDER.index(r["name"]))[0]
