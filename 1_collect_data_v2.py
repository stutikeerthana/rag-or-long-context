"""
STEP 1 (v2) - Scaled-up, resumable data collection.

Differences from v1:
  * papers AND questions are sampled randomly (seeded) -> no "first N" bias
  * logs answer_type and rag_evidence_recall for every question
  * --out lets you keep one file per LLM (e.g. experiments_qwen3b.jsonl)

Usage (resume any time; finished questions are skipped):
  python 1_collect_data_v2.py --papers 300 --questions-per-paper 5
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import metrics, extras  # noqa: E402
from features import extract_features  # noqa: E402
from pipelines import run_rag, run_lc  # noqa: E402
from retriever import Retriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--papers", type=int, default=300)
    ap.add_argument("--questions-per-paper", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(config.DATA_DIR / "experiments.jsonl"))
    args = ap.parse_args()

    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(l)["question_id"] for l in f if l.strip()}
    print(f"model={config.LLM_MODEL} | already done: {len(done)}")

    meta = extras.question_meta(args.split)
    papers = extras.load_sampled(args.split, args.papers, args.seed)
    rng = random.Random(args.seed)
    plan = []
    for p in papers:
        qs = list(p["questions"])
        rng.shuffle(qs)
        plan.append((p, qs[: args.questions_per_paper]))
    total = sum(len(q) for _, q in plan)

    n = 0
    with open(out_path, "a") as fout:
        for p, qs in plan:
            doc, retriever = p["doc"], None
            for q in qs:
                n += 1
                if q["question_id"] in done:
                    continue
                if retriever is None:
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
                m = meta.get(q["question_id"], {"answer_type": "unknown", "evidence": []})
                recall = extras.evidence_recall(m["evidence"],
                                                [h["text"] for h in rag["retrieved"]])
                row = {
                    "paper_id": p["paper_id"], "question_id": q["question_id"],
                    "split": args.split, "question": question, "golds": q["golds"],
                    "model": config.LLM_MODEL, "provider": config.LLM_PROVIDER,
                    "answer_type": m["answer_type"], "rag_evidence_recall": recall,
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
                print(f"   RAG F1={row['rag_f1']:.2f} | LC F1={row['lc_f1']:.2f} | "
                      f"{m['answer_type']} | ev.recall={recall}")
    print("Done ->", out_path)


if __name__ == "__main__":
    main()
