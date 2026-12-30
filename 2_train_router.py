"""
STEP 2 - Create labels from the real experiments and train the learned router.

* Labels: labels.py (quality-cost objective fixed in advance).
* Split BY PAPER: 80% development (train+val) / 20% test. The test papers are not
  touched here at all.
* On the development set, each of 4 classifiers is tuned with grouped, stratified
  5-fold cross-validation (grid search over hyper-parameters). The best model is
  chosen by mean CV macro-F1 (ties -> simpler model). Its probability threshold is
  tuned on out-of-fold predictions, then it is refit on all development data.
* Also trains a QUESTION-ONLY router (same model type, question features only),
  an Adaptive-RAG-style baseline used in step 3.

Usage:  python 2_train_router.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text  # noqa: E402

import config  # noqa: E402
from features import FEATURE_GROUPS, FEATURE_NAMES  # noqa: E402
from labels import load_experiments  # noqa: E402
from router import MODEL_PATH  # noqa: E402
from training import (MODEL_ORDER, X_of, cv_splitter, fit_with_cv, save_split,  # noqa: E402
                          select_best, split_by_paper)

R = config.RESULTS_DIR
QONLY_PATH = config.MODELS_DIR / "question_only_router.joblib"


def main():
    df = load_experiments()
    n_lc = int(df["y"].sum())
    print(f"Loaded {len(df)} questions from {df['paper_id'].nunique()} papers")
    print(f"Labels: RAG={len(df) - n_lc}, LC={n_lc} ({100 * n_lc / len(df):.0f}% LC) "
          f"[quality tolerance {config.QUALITY_TOLERANCE}]")
    df.drop(columns=["features"]).to_csv(R / "experiments_with_labels.csv", index=False)

    tr, va, te = split_by_paper(df)
    save_split(tr, va, te)
    dev = pd.concat([tr, va])
    print(f"Development set: {len(dev)} questions / {dev.paper_id.nunique()} papers | "
          f"Test set (held out): {len(te)} questions / {te.paper_id.nunique()} papers")
    X, y, g = X_of(dev), dev["y"].values, dev["paper_id"].values
    if len(set(y)) < 2:
        raise SystemExit("Only one label class. Collect more data or change QUALITY_TOLERANCE.")

    print("\nTuning 4 classifiers with grouped 5-fold cross-validation...")
    results = []
    for name in MODEL_ORDER:
        r = fit_with_cv(name, X, y, g)
        results.append(r)
        print(f"  {name:20s} CV macro-F1 = {r['cv_mean']:.3f} ± {r['cv_std']:.3f}  "
              f"params={r['params']}")
    comp = pd.DataFrame([{
        "model": r["name"], "cv_macro_f1_mean": round(r["cv_mean"], 4),
        "cv_macro_f1_std": round(r["cv_std"], 4), "threshold": round(r["threshold"], 3),
        "oof_macro_f1_with_threshold": round(r["oof_macro_f1_tuned"], 4),
        "best_params": str(r["params"])} for r in results]
    ).sort_values("cv_macro_f1_mean", ascending=False)
    comp.to_csv(R / "model_comparison.csv", index=False)

    best = select_best(results)
    print(f"\nSelected model: {best['name']} (threshold {best['threshold']:.2f})")

    # ---- feature importance: permutation importance on held-out CV folds ----
    est = clone(best["model"])
    imps = []
    for trn, tst in cv_splitter(y, g).split(X, y, g):
        if len(set(y[trn])) < 2 or len(set(y[tst])) < 2:
            continue
        m = clone(est).fit(X[trn], y[trn])
        pi = permutation_importance(m, X[tst], y[tst], n_repeats=10,
                                    random_state=config.RANDOM_SEED,
                                    scoring="balanced_accuracy")
        imps.append(pi.importances_mean)
    imp = np.maximum(np.mean(imps, axis=0), 0) if imps else np.zeros(len(FEATURE_NAMES))
    importances = dict(zip(FEATURE_NAMES, imp))

    joblib.dump({"model": best["model"], "features": FEATURE_NAMES,
                 "threshold": best["threshold"], "model_name": best["name"],
                 "params": best["params"], "importances": importances,
                 "cv_mean": best["cv_mean"], "cv_std": best["cv_std"],
                 "quality_tolerance": config.QUALITY_TOLERANCE}, MODEL_PATH)
    print("Saved router to", MODEL_PATH)

    # ---- question-only router (Adaptive-RAG-style baseline) ----
    qf = FEATURE_GROUPS["question"]
    qr = fit_with_cv(best["name"], X_of(dev, qf), y, g)
    joblib.dump({"model": qr["model"], "features": qf, "threshold": qr["threshold"],
                 "model_name": best["name"] + " (question features only)"}, QONLY_PATH)
    print(f"Question-only baseline: CV macro-F1 = {qr['cv_mean']:.3f} ± {qr['cv_std']:.3f}")

    # ---- figures ----
    c = comp.sort_values("cv_macro_f1_mean")
    plt.figure(figsize=(7, 4))
    plt.barh(c["model"], c["cv_macro_f1_mean"], xerr=c["cv_macro_f1_std"], capsize=4,
             color=["#C44E52" if m == best["name"] else "#4C72B0" for m in c["model"]])
    plt.xlabel("Macro-F1 (5-fold grouped CV, mean ± std)")
    plt.title("Router model comparison")
    plt.xlim(0, 1); plt.tight_layout()
    plt.savefig(R / "model_comparison.png", dpi=150); plt.close()

    s = pd.Series(importances).sort_values().tail(12)
    plt.figure(figsize=(7, 5))
    s.plot.barh(color="#4C72B0")
    plt.title(f"Feature importance ({best['name']})")
    plt.xlabel("Permutation importance (drop in balanced accuracy, CV folds)")
    plt.tight_layout(); plt.savefig(R / "feature_importance.png", dpi=150); plt.close()

    pred = (best["oof_proba"] >= best["threshold"]).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=[0, 1]),
                           display_labels=["RAG", "LC"]).plot(cmap="Blues")
    plt.title(f"Cross-validated confusion matrix ({best['name']})")
    plt.tight_layout(); plt.savefig(R / "confusion_matrix_cv.png", dpi=150); plt.close()

    tree = best["model"] if best["name"] == "Decision Tree" else DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=5, class_weight="balanced",
        random_state=config.RANDOM_SEED).fit(X, y)
    (R / "decision_tree_rules.txt").write_text(
        export_text(tree, feature_names=FEATURE_NAMES, class_names=["RAG", "LC"]))

    print("\nModel comparison (5-fold grouped CV on development set):")
    print(comp.drop(columns=["best_params"]).to_string(index=False))
    print(f"\nFigures and tables written to {R}")


if __name__ == "__main__":
    main()
