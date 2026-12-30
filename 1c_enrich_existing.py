"""
Adds answer_type and rag_evidence_recall to rows already in experiments.jsonl.
Uses retrieval only (no LLM), so it takes a minute. Safe to re-run.

Usage: python 1c_enrich_existing.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import extras, qasper  # noqa: E402
from retriever import Retriever  # noqa: E402


def main(path=config.DATA_DIR / "experiments.jsonl"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    by_split = defaultdict(list)
    for r in rows:
        by_split[r.get("split", "train")].append(r)
    for split, rs in by_split.items():
        meta = extras.question_meta(split)
        docs = {p["paper_id"]: p["doc"] for p in qasper.load(split)}
        by_paper = defaultdict(list)
        for r in rs:
            by_paper[r["paper_id"]].append(r)
        for pid, prs in by_paper.items():
            doc = docs[pid]
            ret = Retriever(doc.chunks)
            for r in prs:
                m = meta.get(r["question_id"], {"answer_type": "unknown", "evidence": []})
                hits, _ = ret.search(r["question"])
                r["answer_type"] = m["answer_type"]
                r["rag_evidence_recall"] = extras.evidence_recall(
                    m["evidence"], [t for _, _, t in hits])
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Enriched {len(rows)} rows in {path}")


if __name__ == "__main__":
    main()
