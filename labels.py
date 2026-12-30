"""
Turning paired RAG/LC experiment outcomes into routing labels.

The objective is fixed in advance (config.QUALITY_TOLERANCE), NOT tuned after
seeing test results:

  LC  if  F1_LC >= F1_RAG + tolerance              (LC is clearly better: worth the cost)
  LC  if  F1_LC >= F1_RAG  and  cost_LC <= cost_RAG (LC is as good and not more expensive)
  RAG otherwise                                     (cheaper route is good enough)

4_analysis.py additionally shows how results change for other tolerances.
"""
import json
import re

import pandas as pd

import config


def make_label(r, tol: float = config.QUALITY_TOLERANCE) -> str:
    if r["lc_f1"] >= r["rag_f1"] + tol:
        return "LC"
    if r["lc_f1"] >= r["rag_f1"] and r["lc_cost_usd"] <= r["rag_cost_usd"]:
        return "LC"
    return "RAG"


def relabel(df: pd.DataFrame, tol: float) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df.apply(lambda r: make_label(r, tol), axis=1)
    df["y"] = (df["label"] == "LC").astype(int)
    return df


def load_experiments(path=config.DATA_DIR / "experiments.jsonl",
                     tol: float = config.QUALITY_TOLERANCE) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"No experiments found in {path}. Run 1_collect_data.py first.")
    df = pd.DataFrame(rows).drop_duplicates("question_id", keep="last")
    # QASPER contains a few junk questions typed by annotators ("asdf", "asdfasdf").
    # Keep only real questions: at least 3 words of 2+ letters.
    ok = df["question"].apply(lambda q: len(re.findall(r"[A-Za-z]{2,}", str(q))) >= 3)
    if (~ok).sum():
        print(f"[labels] removed {(~ok).sum()} junk/too-short questions "
              f"(e.g. {df.loc[~ok, 'question'].head(3).tolist()})")
    return relabel(df[ok].reset_index(drop=True), tol)
