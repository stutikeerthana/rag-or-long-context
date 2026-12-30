"""
STEP 4 - Deeper analysis for the report / presentation.

A) Ablation study: remove one feature group at a time, retrain (same model type,
   same CV procedure) and measure the change in CV macro-F1 and in test answer
   F1 / cost.  -> which kinds of features actually matter?
B) Quality-tolerance sweep: rebuild labels with tolerance 0 ... 0.30, retrain and
   evaluate on test.  -> how the router trades answer quality for cost.
C) results/SUMMARY.md: all key numbers in plain sentences for the presentation.

Usage:  python 4_analysis.py      (after steps 2 and 3)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

import config  # noqa: E402
from features import FEATURE_GROUPS, FEATURE_NAMES  # noqa: E402
from labels import load_experiments, relabel  # noqa: E402
from router import MODEL_PATH  # noqa: E402
from training import X_of, fit_with_cv, load_split  # noqa: E402

R = config.RESULTS_DIR
TOLERANCES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]


def test_outcome(fit, te, feats):
    p = fit["model"].predict_proba(X_of(te, feats))[:, 1]
    lc = p >= fit["threshold"]
    f1 = np.where(lc, te["lc_f1"], te["rag_f1"])
    cost = np.where(lc, te["lc_cost_usd"], te["rag_cost_usd"])
    return {"test answer F1": float(f1.mean()),
            "test cost (INR)": float(cost.sum() * config.USD_TO_INR),
            "% routed to LC": float(100 * lc.mean()),
            "test routing macro-F1": float(f1_score(te["y"], lc.astype(int), average="macro",
                                                    zero_division=0))}


def main():
    bundle = joblib.load(MODEL_PATH)
    name = bundle["model_name"]
    df = load_experiments()
    tr, va, te = load_split(df)
    dev = pd.concat([tr, va])
    y, g = dev["y"].values, dev["paper_id"].values
    print(f"Model type: {name} | dev {len(dev)} / test {len(te)} questions")

    # ---------------- A) Ablation ----------------
    print("\nA) Ablation study (remove one feature group at a time)...")
    rows = []
    configs = [("All features (ours)", FEATURE_NAMES)]
    configs += [(f"without {grp}", [f for f in FEATURE_NAMES if f not in fs])
                for grp, fs in FEATURE_GROUPS.items()]
    for label, feats in configs:
        fit = fit_with_cv(name, X_of(dev, feats), y, g)
        row = {"configuration": label, "n_features": len(feats),
               "CV macro-F1": round(fit["cv_mean"], 4), "CV std": round(fit["cv_std"], 4),
               **{k: round(v, 4) for k, v in test_outcome(fit, te, feats).items()}}
        rows.append(row)
        print(f"  {label:22s} CV macro-F1 {row['CV macro-F1']:.3f} | test F1 "
              f"{row['test answer F1']:.3f} | cost ₹{row['test cost (INR)']:.2f}")
    abl = pd.DataFrame(rows)
    base = abl.iloc[0]["CV macro-F1"]
    abl["drop vs all (CV macro-F1)"] = (base - abl["CV macro-F1"]).round(4)
    abl.to_csv(R / "ablation.csv", index=False)

    a = abl.iloc[1:].sort_values("drop vs all (CV macro-F1)")
    plt.figure(figsize=(7, 4))
    plt.barh(a["configuration"], a["drop vs all (CV macro-F1)"],
             color=["#C44E52" if v > 0 else "#8C8C8C" for v in a["drop vs all (CV macro-F1)"]])
    plt.axvline(0, color="k", lw=.8)
    plt.xlabel("Drop in CV macro-F1 when the group is removed (higher = more important)")
    plt.title("Ablation study: feature groups")
    plt.tight_layout(); plt.savefig(R / "ablation.png", dpi=150); plt.close()

    # ---------------- B) Tolerance sweep ----------------
    print("\nB) Quality-tolerance sweep...")
    trows = []
    for tol in TOLERANCES:
        d2 = relabel(df, tol)
        tr2, va2, te2 = load_split(d2)
        dev2 = pd.concat([tr2, va2])
        y2 = dev2["y"].values
        if len(set(y2)) < 2:
            print(f"  tol={tol:.2f}: only one label class, skipped"); continue
        fit = fit_with_cv(name, X_of(dev2), y2, dev2["paper_id"].values)
        out = test_outcome(fit, te2, FEATURE_NAMES)
        trows.append({"tolerance": tol, "% LC labels": round(100 * d2["y"].mean(), 1),
                      **{k: round(v, 4) for k, v in out.items()}})
        print(f"  tol={tol:.2f}: LC labels {trows[-1]['% LC labels']:5.1f}% | test F1 "
              f"{out['test answer F1']:.3f} | cost ₹{out['test cost (INR)']:.2f} | "
              f"routed to LC {out['% routed to LC']:.0f}%")
    tol_df = pd.DataFrame(trows)
    tol_df.to_csv(R / "tolerance_sweep.csv", index=False)

    final = pd.read_csv(R / "final_results.csv")
    plt.figure(figsize=(8, 5.5))
    if len(tol_df):
        plt.plot(tol_df["test cost (INR)"], tol_df["test answer F1"], "-o", color="#C44E52",
                 label="Learned router at different tolerances")
        for _, r in tol_df.iterrows():
            plt.annotate(f"tol={r['tolerance']:.2f}", (r["test cost (INR)"],
                                                     r["test answer F1"]),
                         textcoords="offset points", xytext=(6, -10), fontsize=8)
    for sname, mk in [("Always RAG", "s"), ("Always LC", "D"), ("Self-Route (simulated)", "^")]:
        r = final[final.System == sname]
        if len(r):
            plt.scatter(r["Total cost (INR)"], r["Answer F1"], marker=mk, s=90, label=sname)
    plt.xlabel("Total cost on test set (₹)"); plt.ylabel("Mean answer F1")
    plt.title("Quality-cost trade-off controlled by the tolerance")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(R / "tolerance_tradeoff.png", dpi=150); plt.close()

    # ---------------- C) Summary ----------------
    write_summary(df, tr, va, te, bundle, final, abl, tol_df)
    print(f"\nSaved ablation.csv, tolerance_sweep.csv, figures and SUMMARY.md to {R}")


def write_summary(df, tr, va, te, bundle, final, abl, tol_df):
    g = lambda s, c: float(final.loc[final.System == s, c].iloc[0])  # noqa: E731
    ours = "Learned router (OURS)"
    comp = pd.read_csv(R / "model_comparison.csv")
    pc = pd.read_csv(R / "paired_comparisons.csv")
    ci = pd.read_csv(R / "confidence_intervals.csv")
    pcr = lambda o: pc[pc.Comparison == f"Ours vs {o}"].iloc[0]  # noqa: E731
    n_lc = int(df["y"].sum())
    abl2 = abl.iloc[1:].sort_values("drop vs all (CV macro-F1)", ascending=False)
    top_groups = ", ".join(f"{r['configuration'].replace('without ', '')} "
                           f"(macro-F1 change when removed: "
                           f"{-r['drop vs all (CV macro-F1)']:+.3f})"
                           for _, r in abl2.head(3).iterrows())
    lines = [
        "# Final results summary (auto-generated - check numbers against the CSV files)",
        "",
        "## Data",
        f"- {len(df)} questions from {df.paper_id.nunique()} QASPER papers; "
        f"both RAG and LC were run on every question (LLM: {df['model'].iloc[0]}).",
        f"- Labels (tolerance {bundle.get('quality_tolerance')}): RAG {len(df) - n_lc}, "
        f"LC {n_lc} ({100 * n_lc / len(df):.0f}% LC).",
        f"- Split by paper: development {len(tr) + len(va)} questions "
        f"({tr.paper_id.nunique() + va.paper_id.nunique()} papers), "
        f"test {len(te)} questions ({te.paper_id.nunique()} unseen papers).",
        "",
        "## Router model",
        f"- Selected: **{bundle['model_name']}**, CV macro-F1 "
        f"{bundle['cv_mean']:.3f} ± {bundle['cv_std']:.3f} (5-fold grouped CV), "
        f"threshold {bundle['threshold']:.2f}, params {bundle['params']}.",
        "- All models (CV macro-F1): " + "; ".join(
            f"{r['model']} {r['cv_macro_f1_mean']:.3f}±{r['cv_macro_f1_std']:.3f}"
            for _, r in comp.iterrows()) + ".",
        "",
        "## Test results (unseen papers)",
        f"- Our router: answer F1 **{g(ours, 'Answer F1'):.3f}**, cost "
        f"**₹{g(ours, 'Total cost (INR)'):.2f}**, {g(ours, '% routed to LC'):.0f}% routed to LC.",
        f"- Always LC: F1 {g('Always LC', 'Answer F1'):.3f}, cost "
        f"₹{g('Always LC', 'Total cost (INR)'):.2f}.  Always RAG: F1 "
        f"{g('Always RAG', 'Answer F1'):.3f}, cost ₹{g('Always RAG', 'Total cost (INR)'):.2f}.",
        f"- **Cost saving vs Always LC: {g(ours, 'Cost saving vs Always LC (%)'):.1f}%** "
        f"(95% CI {pcr('Always LC')['Cost saving 95% CI']}), keeping "
        f"**{g(ours, 'F1 as % of Always LC'):.0f}%** of Always-LC's F1.",
    ]
    for other in ["Self-Route (simulated)", "Question-only router (Adaptive-RAG style)",
                  "Rule-based router", "Always RAG"]:
        if (pc.Comparison == f"Ours vs {other}").any():
            r = pcr(other)
            lines.append(f"- vs {other}: F1 difference {r['F1 difference (ours - other)']:+.3f} "
                         f"(95% CI {r['F1 diff 95% CI']}), cost saving "
                         f"{r['Cost saving % (ours vs other)']:+.1f}%.")
    lines += [
        f"- Oracle (perfect router): F1 {g('Oracle (upper bound)', 'Answer F1'):.3f} at "
        f"₹{g('Oracle (upper bound)', 'Total cost (INR)'):.2f} -> room for improvement.",
        f"- Our F1 95% CI: {ci[ci.System == ours]['F1 95% CI'].iloc[0]}.",
        "",
        "## Ablation (most important feature groups = biggest drop when removed)",
        f"- {top_groups}.",
        "",
        "## Tolerance sweep",
    ]
    for _, r in tol_df.iterrows():
        lines.append(f"- tolerance {r['tolerance']:.2f}: {r['% LC labels']:.0f}% LC labels, "
                     f"test F1 {r['test answer F1']:.3f}, cost ₹{r['test cost (INR)']:.2f}, "
                     f"{r['% routed to LC']:.0f}% routed to LC.")
    (R / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
