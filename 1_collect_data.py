"""
STEP 1 - Build the REAL experimental dataset.

For every QASPER (paper, question):
  1. extract router features (before answering)
  2. run RAG   -> answer, tokens, latency, cost, F1 vs reference
  3. run LC    -> answer, tokens, latency, cost, F1 vs reference
  4. append one row to data/experiments.jsonl

The script is RESUMABLE: re-run it and it skips questions already done.

Usage:
  python 1_collect_data.py --papers 60 --questions-per-paper 3
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import qasper, metrics  # noqa: E402
from features import extract_features  # noqa: E402
from pipelines import run_rag, run_lc  # noqa: E402
from retriever import Retriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--papers", type=int, default=60)
    ap.add_argument("--questions-per-paper", type=int, default=3)
    ap.add_argument("--out", default=str(config.DATA_DIR / "experiments.jsonl"))
    args = ap.parse_args()

    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(l)["question_id"] for l in f if l.strip()}
    print(f"Provider={config.LLM_PROVIDER} model={config.LLM_MODEL} | already done: {len(done)}")

    papers = qasper.load(args.split, max_papers=args.papers)
    total = sum(min(len(p["questions"]), args.questions_per_paper) for p in papers)
    n = 0
    with open(out_path, "a") as fout:
        for p in papers:
            doc = p["doc"]
            retriever = None
            for q in p["questions"][: args.questions_per_paper]:
                n += 1
                if q["question_id"] in done:
                    continue
                if retriever is None:  # index each paper once
                    retriever = Retriever(doc.chunks)
                question = q["question"]
                print(f"[{n}/{total}] {p['paper_id']} | {question[:70]}")
                try:
                    feats = extract_features(doc, question, retriever)
                    rag = run_rag(doc, question, retriever)
                    time.sleep(config.SLEEP_BETWEEN_CALLS)
                    lc = run_lc(doc, question)
                    time.sleep(config.SLEEP_BETWEEN_CALLS)
                except Exception as e:
                    print(f"   ERROR: {e}  (skipping; re-run later to retry)")
                    continue

                row = {
                    "paper_id": p["paper_id"], "question_id": q["question_id"],
                    "split": args.split, "question": question, "golds": q["golds"],
                    "model": config.LLM_MODEL, "provider": config.LLM_PROVIDER,
                    "features": feats,
                    "rag_answer": rag["answer"], "lc_answer": lc["answer"],
                    "rag_f1": metrics.best_f1(rag["answer"], q["golds"]),
                    "lc_f1": metrics.best_f1(lc["answer"], q["golds"]),
                    "rag_em": metrics.best_em(rag["answer"], q["golds"]),
                    "lc_em": metrics.best_em(lc["answer"], q["golds"]),
                    "rag_tokens": rag["total_tokens"], "lc_tokens": lc["total_tokens"],
                    "rag_latency_s": rag["latency_s"], "lc_latency_s": lc["latency_s"],
                    "rag_cost_usd": rag["cost_usd"], "lc_cost_usd": lc["cost_usd"],
                    "lc_truncated": lc.get("truncated", False),
                }
                fout.write(json.dumps(row) + "\n")
                fout.flush()
                print(f"   RAG F1={row['rag_f1']:.2f} tok={row['rag_tokens']:>6} | "
                      f"LC F1={row['lc_f1']:.2f} tok={row['lc_tokens']:>6}")
    print("Done. Results in", out_path)


if __name__ == "__main__":
    main()
