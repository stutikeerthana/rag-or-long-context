"""
STEP 1b - Recompute router features for ALL collected questions.

Use this after the feature extractor changes (e.g. new semantic features).
It needs NO LLM calls: features only use the paper, the question and retrieval.
The answers, F1, tokens and costs already collected are kept as they are.

Usage:  python 1b_recompute_features.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import qasper  # noqa: E402
from features import extract_features  # noqa: E402
from retriever import Retriever  # noqa: E402

PATH = config.DATA_DIR / "experiments.jsonl"


def main():
    rows = [json.loads(l) for l in open(PATH) if l.strip()]
    print(f"Recomputing features for {len(rows)} questions (no LLM calls)...")
    docs = {}
    for split in sorted({r.get("split", "train") for r in rows}):
        for p in qasper.load(split):
            docs[p["paper_id"]] = p["doc"]

    shutil.copy(PATH, PATH.with_suffix(".jsonl.bak"))
    retrievers = {}
    for n, r in enumerate(rows, 1):
        pid = r["paper_id"]
        if pid not in retrievers:
            retrievers = {pid: Retriever(docs[pid].chunks)}  # keep one paper in memory
        r["features"] = extract_features(docs[pid], r["question"], retrievers[pid])
        if n % 25 == 0 or n == len(rows):
            print(f"  {n}/{len(rows)}")
    with open(PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("Done. (Backup of the old file: experiments.jsonl.bak)")


if __name__ == "__main__":
    main()
