"""
STEP 3 - Evaluate all routing strategies on the held-out TEST papers.

Both RAG and LC were run for every question in step 1, so we can compute exactly
what each strategy would have produced, on identical answers:

  Always RAG                       baseline
  Always LC                        baseline
  Rule-based router                fixed hand-picked thresholds
  Question-only router             Adaptive-RAG-style (Jeong et al., 2024): learned,
                                   but sees only question features
  Self-Route (simulated)           Li et al., 2024: try RAG; if it says
                                   "Unanswerable", fall back to LC (pays for both)
  Learned router (OURS)            all features
  Oracle                           upper bound: always the labelled best route

Also computes 95% bootstrap confidence intervals (2,000 resamples of the test
questions) for answer F1, cost, and the key paired differences.

Usage:  python 3_evaluate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score  # noqa: E402

import config  # noqa: E402
from labels import load_experiments  # noqa: E402
from metrics import _canon  # noqa: E402
from router import LearnedRouter, RuleRouter  # noqa: E402
from training import load_split  # noqa: E402

R = config.RESULTS_DIR
OURS = "Learned router (OURS)"
QONLY_PATH = config.MODELS_DIR / "question_only_router.joblib"
B = 2000


def outcome(row, route):
    k = "rag" if route == "RAG" else "lc"
    return {"f1": row[f"{k}_f1"], "em": row[f"{k}_em"], "tokens": row[f"{k}_tokens"],
            "cost": row[f"{k}_cost_usd"], "latency": row[f"{k}_latency_s"], "route": route}


def self_route(row):
    if _canon(row["rag_answer"]) == "Unanswerable":
        lc = outcome(row, "LC")
        return {**lc, "tokens": row["rag_tokens"] + row["lc_tokens"],
                "cost": row["rag_cost_usd"] + row["lc_cost_usd"],
                "latency": row["rag_latency_s"] + row["lc_latency_s"]}
    return outcome(row, "RAG")


def routes_of(router, df):
    p = router.prob_lc(list(df["features"]))
    return ["LC" if x >= router.threshold else "RAG" for x in p]


def summarise(name, outs, labels):
    d = pd.DataFrame(outs)
    pred = (d.route == "LC").astype(int)
    true = np.array([l == "LC" for l in labels]).astype(int)
    return {
        "System": name,
        "Answer F1": d.f1.mean(), "Exact Match": d.em.mean(),
        "Total tokens": int(d.tokens.sum()), "Avg tokens/question": d.tokens.mean(),
        "Total cost (USD)": d.cost.sum(), "Total cost (INR)": d.cost.sum() * config.USD_TO_INR,
        "Avg latency (s)": d.latency.mean(),
        "% routed to LC": 100 * pred.mean(),
        "Routing accuracy": float((pred.values == true).mean()),
        "Routing macro-F1": f1_score(true, pred, average="macro", zero_division=0),
    }


def bootstrap(systems, rng):
    """95% CIs for each system's mean F1 and total cost, plus paired differences."""
    names = list(systems)
    f1 = {n: np.array([o["f1"] for o in systems[n]]) for n in names}
    cost = {n: np.array([o["cost"] for o in systems[n]]) for n in names}
    n = len(f1[names[0]])
    idx = rng.integers(0, n, size=(B, n))
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))  # noqa: E731
    rows = []
    for s in names:
        lo, hi = ci(f1[s][idx].mean(1))
        clo, chi = ci(cost[s][idx].sum(1) * config.USD_TO_INR)
        rows.append({"System": s, "F1 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                     "Cost INR 95% CI": f"[{clo:.2f}, {chi:.2f}]"})
    comps = []
    if OURS in names:
        for other in ["Always LC", "Always RAG", "Self-Route (simulated)", "Rule-based router",
                      "Question-only router (Adaptive-RAG style)"]:
            if other not in names:
                continue
            df1 = (f1[OURS][idx] - f1[other][idx]).mean(1)
            saving = 100 * (1 - cost[OURS][idx].sum(1) / np.maximum(cost[other][idx].sum(1),
                                                                     1e-12))
            comps.append({"Comparison": f"Ours vs {other}",
                          "F1 difference (ours - other)": round(float(
                              (f1[OURS] - f1[other]).mean()), 4),
                          "F1 diff 95% CI": "[%.3f, %.3f]" % ci(df1),
                          "P(ours has higher F1)": round(float((df1 > 0).mean()), 3),
                          "Cost saving % (ours vs other)": round(float(
                              100 * (1 - cost[OURS].sum() / max(cost[other].sum(), 1e-12))), 1),
                          "Cost saving 95% CI": "[%.1f, %.1f]" % ci(saving)})
    return pd.DataFrame(rows), pd.DataFrame(comps)


def main():
    df = load_experiments()
    if not (config.DATA_DIR / "split.json").exists() or not LearnedRouter.available():
        raise SystemExit("Train the router first: python 2_train_router.py")
    _, _, te = load_split(df)
    print(f"Evaluating on {len(te)} TEST questions from {te.paper_id.nunique()} unseen papers")

    labels = te["label"].tolist()
    rows = [r for _, r in te.iterrows()]
    rule = RuleRouter()
    ours = LearnedRouter()
    systems = {
        "Always RAG": [outcome(r, "RAG") for r in rows],
        "Always LC": [outcome(r, "LC") for r in rows],
        "Rule-based router": [outcome(r, rule.decide(r["features"])["route"]) for r in rows],
    }
    if QONLY_PATH.exists():
        q = LearnedRouter(QONLY_PATH)
        systems["Question-only router (Adaptive-RAG style)"] = [
            outcome(r, rt) for r, rt in zip(rows, routes_of(q, te))]
    systems["Self-Route (simulated)"] = [self_route(r) for r in rows]
    our_routes = routes_of(ours, te)
    systems[OURS] = [outcome(r, rt) for r, rt in zip(rows, our_routes)]
    systems["Oracle (upper bound)"] = [outcome(r, l) for r, l in zip(rows, labels)]

    res = pd.DataFrame([summarise(n, o, labels) for n, o in systems.items()])
    lc_cost = res.loc[res.System == "Always LC", "Total cost (USD)"].iloc[0]
    lc_f1 = res.loc[res.System == "Always LC", "Answer F1"].iloc[0]
    res["Cost saving vs Always LC (%)"] = 100 * (1 - res["Total cost (USD)"] / lc_cost)
    res["F1 as % of Always LC"] = 100 * res["Answer F1"] / max(lc_f1, 1e-12)
    res.to_csv(R / "final_results.csv", index=False)

    ci_table, comps = bootstrap(systems, np.random.default_rng(config.RANDOM_SEED))
    ci_table.to_csv(R / "confidence_intervals.csv", index=False)
    comps.to_csv(R / "paired_comparisons.csv", index=False)

    pd.set_option("display.width", 250)
    show = res[["System", "Answer F1", "Exact Match", "Avg tokens/question",
                "Total cost (INR)", "Avg latency (s)", "% routed to LC",
                "Cost saving vs Always LC (%)"]].round(3)
    print("\n" + show.to_string(index=False))
    print("\n95% bootstrap confidence intervals:\n" + ci_table.to_string(index=False))
    print("\nPaired comparisons (ours vs others):\n" + comps.to_string(index=False))

    # ---- Figure 1: quality vs cost ----
    plt.figure(figsize=(8.5, 5.5))
    for _, r in res.iterrows():
        is_ours = r.System == OURS
        plt.scatter(r["Total cost (INR)"], r["Answer F1"], s=260 if is_ours else 110,
                    marker="*" if is_ours else "o", zorder=3,
                    color="#C44E52" if is_ours else "#4C72B0")
        plt.annotate(r.System.replace(" (Adaptive-RAG style)", "\n(Adaptive-RAG style)"),
                     (r["Total cost (INR)"], r["Answer F1"]), textcoords="offset points",
                     xytext=(8, 4), fontsize=8)
    plt.xlabel("Total estimated cost on test set (₹)  →  cheaper to the left")
    plt.ylabel("Mean answer F1  →  better upwards")
    plt.title("Quality vs cost of routing strategies (test set)")
    plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(R / "quality_vs_cost.png", dpi=150); plt.close()

    # ---- Figure 2: bars ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    short = {OURS: "OURS", "Question-only router (Adaptive-RAG style)": "Question-only",
             "Self-Route (simulated)": "Self-Route", "Oracle (upper bound)": "Oracle",
             "Rule-based router": "Rule-based"}
    names = [short.get(s, s) for s in res.System]
    for a, col, title in zip(ax, ["Answer F1", "Avg tokens/question", "Avg latency (s)"],
                             ["Answer F1 (higher is better)", "Tokens per question",
                              "Latency per question (s)"]):
        a.bar(names, res[col], color=["#C44E52" if n == "OURS" else "#4C72B0" for n in names])
        a.set_title(title); a.tick_params(axis="x", rotation=35, labelsize=8)
        for lab in a.get_xticklabels():
            lab.set_ha("right")
    plt.tight_layout(); plt.savefig(R / "comparison_bars.png", dpi=150); plt.close()

    # ---- Figure 3: test confusion matrix of our router ----
    true = [1 if l == "LC" else 0 for l in labels]
    pred = [1 if r == "LC" else 0 for r in our_routes]
    ConfusionMatrixDisplay(confusion_matrix(true, pred, labels=[0, 1]),
                           display_labels=["RAG", "LC"]).plot(cmap="Blues")
    plt.title("Test confusion matrix (learned router)")
    plt.tight_layout(); plt.savefig(R / "confusion_matrix_test.png", dpi=150); plt.close()

    # ---- Figure 4: when is LC better? ----
    plt.figure(figsize=(7, 4.5))
    col = df["label"].map({"RAG": "#4C72B0", "LC": "#DD8452"})
    plt.scatter([f["log_doc_tokens"] for f in df.features],
                [f["best_sent_sim_retrieved"] for f in df.features], c=col, alpha=.6)
    plt.xlabel("log(document tokens)"); plt.ylabel("Best sentence similarity in retrieved chunks")
    plt.title("Real labels: blue = RAG preferred, orange = LC preferred")
    plt.tight_layout(); plt.savefig(R / "label_scatter.png", dpi=150); plt.close()

    print(f"\nSaved results and figures to {R}")


if __name__ == "__main__":
    main()
