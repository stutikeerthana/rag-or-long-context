"""
Extras for the scaled-up experiments:
  * answer_type per question (yes_no / extractive / abstractive / unanswerable)
  * evidence recall of the retriever, using QASPER's gold evidence paragraphs
  * random (seeded) sampling of papers instead of "first N papers"
"""
import json
import random
from collections import Counter

import qasper
from metrics import normalize_answer

SHINGLE = 5


def answer_type(ans: dict) -> str:
    if ans.get("unanswerable"):
        return "unanswerable"
    if ans.get("extractive_spans"):
        return "extractive"
    if ans.get("yes_no") is not None:
        return "yes_no"
    if ans.get("free_form_answer"):
        return "abstractive"
    return "unanswerable"


def question_meta(split: str = "train") -> dict:
    """question_id -> {answer_type (majority over annotators), evidence (list per annotator)}"""
    qasper.download()
    fname = {"train": "qasper-train-v0.3.json", "dev": "qasper-dev-v0.3.json"}[split]
    with open(qasper.QDIR / fname) as f:
        raw = json.load(f)
    meta = {}
    for paper in raw.values():
        for qa in paper.get("qas", []):
            types, evid = [], []
            for a in qa.get("answers", []):
                ans = a["answer"]
                types.append(answer_type(ans))
                evid.append([e for e in ans.get("evidence", [])
                             if e and "FLOAT SELECTED" not in e])
            if types:
                meta[qa["question_id"]] = {
                    "answer_type": Counter(types).most_common(1)[0][0],
                    "evidence": evid}
    return meta


def _shingles(text: str, n: int = SHINGLE) -> set:
    t = normalize_answer(text).split()
    if len(t) < n:
        return {" ".join(t)} if t else set()
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}


def evidence_recall(evidence_per_annotator: list, retrieved_texts: list):
    """Share of gold evidence paragraphs found in the retrieved chunks (best annotator).
    A paragraph counts as retrieved if >=50% of its 5-word shingles occur in the
    retrieved text. Returns None when no annotator gave evidence (e.g. unanswerable)."""
    pool = _shingles(" ".join(retrieved_texts))
    best = None
    for ev in evidence_per_annotator:
        if not ev:
            continue
        hit = 0
        for p in ev:
            sh = _shingles(p)
            if sh and len(sh & pool) / len(sh) >= 0.5:
                hit += 1
        r = hit / len(ev)
        best = r if best is None else max(best, r)
    return best


def load_sampled(split: str, n_papers: int, seed: int = 42) -> list:
    papers = qasper.load(split)
    random.Random(seed).shuffle(papers)
    return papers[:n_papers]
