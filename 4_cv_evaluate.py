"""
STEP 4 - Robust evaluation for the scaled-up dataset.

* 5-fold GROUPED cross-validation (grouped by paper): every question gets an
  out-of-fold router probability from a model that never saw its paper.
* Compares Always RAG / Always LC / Self-Route / Oracle / learned routers.
* Quality-cost Pareto curve: sweep the LC budget from 0% to 100%.
* Matched-budget RANDOM baseline: a router that sends the same share of queries
  to LC but at random. A real router must beat this line.
* Paper-level bootstrap 95% CIs for the router vs Always RAG.
* Breakdown by answer type and evidence-recall analysis (if columns exist).

Utility (report Eq. 2, with cost measured in tokens):
    U = mean F1  -  lambda * (mean tokens per question / 1000)

Usage: python 4_cv_evaluate.py --data data/experiments.jsonl --lam 0.01
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import config  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402
from labels import load_experiments  # noqa: E402
from metrics import _canon  # noqa: E402

SEED = config.RANDOM_SEED
R = config.RESULTS_DIR


def models():
    return {
        "Logistic Regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000,
                                                 random_state=SEED)),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=5, class_weight="balanced",
            random_state=SEED, n_jobs=-1),
        "Gradient Boosting": lambda: GradientBoostingClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
            random_state=SEED),
    }


def X_of(df):
    return np.array([[f[n] for n in FEATURE_NAMES] for f in df["features"]])


def oof_probs(df, make, k=5):
    X, y, g = X_of(df), df["y"].values, df["paper_id"].values
    p = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=k).split(X, y, g):
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        m = make().fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def stats(df, lc_mask):
    m = np.asarray(lc_mask, bool)
    pick = lambda a, b: np.where(m, df[a].values, df[b].values)
    return {"f1": pick("lc_f1", "rag_f1"), "tokens": pick("lc_tokens", "rag_tokens"),
            "latency": pick("lc_latency_s", "rag_latency_s"),
            "cost": pick("lc_cost_usd", "rag_cost_usd")}


def self_route(df):
    fb = np.array([_canon(a) == "Unanswerable" for a in df["rag_answer"]])
    s = stats(df, fb)
    s["tokens"] = np.where(fb, df.rag_tokens + df.lc_tokens, df.rag_tokens)
    s["latency"] = np.where(fb, df.rag_latency_s + df.lc_latency_s, df.rag_latency_s)
    s["cost"] = np.where(fb, df.rag_cost_usd + df.lc_cost_usd, df.rag_cost_usd)
    return s, fb.mean()


def row(name, s, lc_rate, lam):
    f1, tok = s["f1"].mean(), s["tokens"].mean()
    return {"System": name, "F1": f1, "Avg tokens": tok,
            "Avg latency (s)": s["latency"].mean(), "Total cost (USD)": s["cost"].sum(),
            "% to LC": 100 * lc_rate, "Utility": f1 - lam * tok / 1000}


def boot_ci(df, lc_mask, n=1000, seed=SEED):
    """Paper-level bootstrap of (router F1 - Always-RAG F1) and token saving vs Always LC."""
    rng = np.random.default_rng(seed)
    s = stats(df, lc_mask)
    d = pd.DataFrame({"pid": df.paper_id.values, "f1": s["f1"], "rag": df.rag_f1.values,
                      "tok": s["tokens"], "lc_tok": df.lc_tokens.values})
    grp = {k: v for k, v in d.groupby("pid")}
    ids = list(grp)
    dF, sav = [], []
    for _ in range(n):
        b = pd.concat([grp[i] for i in rng.choice(ids, len(ids))])
        dF.append(b.f1.mean() - b.rag.mean())
        sav.append(100 * (1 - b.tok.sum() / b.lc_tok.sum()))
    q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
    return q(dF), q(sav)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "experiments.jsonl"))
    ap.add_argument("--lam", type=float, default=0.01,
                    help="F1 you would pay per 1000 extra tokens per question")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    df = load_experiments(args.data).reset_index(drop=True)
    print(f"{len(df)} questions | {df.paper_id.nunique()} papers | "
          f"labels {df.label.value_counts().to_dict()}")
    k = min(args.folds, df.paper_id.nunique())

    # ---------- baselines ----------
    n = len(df)
    rows = [row("Always RAG", stats(df, np.zeros(n)), 0, args.lam),
            row("Always LC", stats(df, np.ones(n)), 1, args.lam)]
    sr, sr_rate = self_route(df)
    rows.append(row("Self-Route", sr, sr_rate, args.lam))
    oracle = (df.lc_f1 > df.rag_f1).values
    rows.append(row("Oracle", stats(df, oracle), oracle.mean(), args.lam))

    # ---------- learned routers (out-of-fold) ----------
    probs, curves = {}, {}
    rag_f1, lc_f1 = df.rag_f1.mean(), df.lc_f1.mean()
    rag_t, lc_t = df.rag_tokens.mean(), df.lc_tokens.mean()
    for name, make in models().items():
        p = oof_probs(df, make, k)
        probs[name] = p
        pts = []
        for rate in np.linspace(0, 1, 41):
            thr = np.quantile(p, 1 - rate) if 0 < rate < 1 else (np.inf if rate == 0 else -np.inf)
            s = stats(df, p >= thr)
            pts.append((rate, s["f1"].mean(), s["tokens"].mean()))
        curves[name] = np.array(pts)
        best = max(pts, key=lambda t: t[1] - args.lam * t[2] / 1000)   # utility-optimal budget
        thr = np.quantile(p, 1 - best[0]) if 0 < best[0] < 1 else (np.inf if best[0] == 0 else -np.inf)
        mask = p >= thr
        rows.append(row(f"Router: {name} (OOF)", stats(df, mask), mask.mean(), args.lam))
        (lo, hi), (slo, shi) = boot_ci(df, mask)
        print(f"{name:20s} dF1 vs RAG = {stats(df, mask)['f1'].mean() - rag_f1:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] | token saving vs LC "
              f"{100*(1-stats(df, mask)['tokens'].sum()/df.lc_tokens.sum()):.1f}% "
              f"[{slo:.1f}, {shi:.1f}]")

    res = pd.DataFrame(rows)
    lc_cost = res.loc[res.System == "Always LC", "Total cost (USD)"].iloc[0]
    res["Cost saving vs LC (%)"] = 100 * (1 - res["Total cost (USD)"] / lc_cost)
    res.to_csv(R / "cv_results.csv", index=False)
    print("\n" + res.round(4).to_string(index=False))
    print("(Router operating points are chosen on the same out-of-fold scores, so treat the "
          "single-point utility as slightly optimistic; the Pareto curve is the fair view.)")

    # ---------- Pareto figure with matched-random baseline ----------
    plt.figure(figsize=(8, 5.5))
    r = np.linspace(0, 1, 41)
    plt.plot((1 - r) * rag_t + r * lc_t, (1 - r) * rag_f1 + r * lc_f1, "k--",
             label="Random routing (matched LC share)")
    for name, c in curves.items():
        plt.plot(c[:, 2], c[:, 1], marker=".", label=name)
    for nm, mk, col in (("Always RAG", "s", "tab:green"), ("Always LC", "s", "tab:red")):
        rr = res[res.System == nm].iloc[0]
        plt.scatter(rr["Avg tokens"], rr["F1"], marker=mk, s=90, color=col, zorder=5, label=nm)
    for nm, mk, col in (("Self-Route", "D", "tab:purple"), ("Oracle", "*", "gold")):
        rr = res[res.System == nm].iloc[0]
        plt.scatter(rr["Avg tokens"], rr["F1"], marker=mk, s=140, color=col,
                    edgecolor="k", zorder=5, label=nm)
    plt.xlabel("Average tokens per question"); plt.ylabel("Mean answer F1")
    plt.title("Quality-cost trade-off (5-fold grouped CV)")
    plt.grid(alpha=.3); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(R / "cv_pareto.png", dpi=150); plt.close()

    # ---------- by answer type ----------
    if "answer_type" in df.columns:
        g = df.groupby("answer_type").agg(
            n=("rag_f1", "size"), RAG_F1=("rag_f1", "mean"), LC_F1=("lc_f1", "mean"),
            LC_better_pct=("y", lambda s: 100 * s.mean()),
            RAG_tokens=("rag_tokens", "mean"), LC_tokens=("lc_tokens", "mean"))
        g.to_csv(R / "by_answer_type.csv")
        print("\nBy answer type:\n" + g.round(3).to_string())

    # ---------- retrieval evidence recall vs which route wins ----------
    if "rag_evidence_recall" in df.columns and df.rag_evidence_recall.notna().any():
        d = df.dropna(subset=["rag_evidence_recall"]).copy()
        d["recall_bin"] = pd.cut(d.rag_evidence_recall, [-0.01, 0.0, 0.5, 0.99, 1.0],
                                 labels=["0 (missed)", "(0,0.5]", "(0.5,1)", "1 (all found)"])
        g2 = d.groupby("recall_bin", observed=True).agg(
            n=("rag_f1", "size"), RAG_F1=("rag_f1", "mean"), LC_F1=("lc_f1", "mean"),
            LC_better_pct=("y", lambda s: 100 * s.mean()))
        g2.to_csv(R / "by_evidence_recall.csv")
        print(f"\nMean evidence recall of RAG top-5: {d.rag_evidence_recall.mean():.3f}")
        print("RAG vs LC by evidence recall:\n" + g2.round(3).to_string())

    print(f"\nSaved cv_results.csv, cv_pareto.png and breakdown tables to {R}")


if __name__ == "__main__":
    main()
