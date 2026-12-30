"""
QASPER loader (questions about NLP research papers, Dasigi et al. 2021).

Downloads the official release once into data/qasper/ and turns it into a simple
list of papers, each with its document text and its questions + reference answers.
"""
import io
import json
import tarfile
import urllib.request

import config
from document import Document

QASPER_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
QDIR = config.DATA_DIR / "qasper"


def download():
    if (QDIR / "qasper-train-v0.3.json").exists():
        return
    QDIR.mkdir(parents=True, exist_ok=True)
    print("Downloading QASPER (~10 MB)...")
    try:
        data = urllib.request.urlopen(QASPER_URL, timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for m in tar.getmembers():
                if m.name.endswith(".json"):
                    m.name = m.name.split("/")[-1]
                    tar.extract(m, QDIR)
        print("QASPER saved to", QDIR)
    except Exception as e:
        print(f"Direct download failed ({e}). Trying HuggingFace...")
        _download_from_hf()


def _as_list_of_dicts(x):
    """HF parquet stores lists-of-dicts as dict-of-lists; convert back."""
    if isinstance(x, dict):
        keys = list(x.keys())
        n = len(x[keys[0]]) if keys else 0
        return [{k: x[k][i] for k in keys} for i in range(n)]
    return list(x)


def _download_from_hf():
    from datasets import load_dataset
    for split, fname in (("train", "qasper-train-v0.3.json"),
                         ("validation", "qasper-dev-v0.3.json")):
        ds = load_dataset("allenai/qasper", split=split, revision="refs/convert/parquet")
        out = {}
        for row in ds:
            full_text = [{"section_name": s["section_name"], "paragraphs": list(s["paragraphs"])}
                         for s in _as_list_of_dicts(row["full_text"])]
            qas = []
            for q in _as_list_of_dicts(row["qas"]):
                answers = []
                ans_field = q["answers"]
                ans_list = _as_list_of_dicts(ans_field) if isinstance(ans_field, dict) else ans_field
                for a in ans_list:
                    inner = a["answer"] if isinstance(a, dict) and "answer" in a else a
                    if isinstance(inner, dict) and isinstance(inner.get("unanswerable"), list):
                        inner = _as_list_of_dicts(inner)
                    for one in (inner if isinstance(inner, list) else [inner]):
                        answers.append({"answer": one})
                qas.append({"question": q["question"], "question_id": q["question_id"],
                            "answers": answers})
            out[row["id"]] = {"title": row["title"], "abstract": row["abstract"],
                              "full_text": full_text, "qas": qas}
        with open(QDIR / fname, "w") as f:
            json.dump(out, f)
    print("QASPER saved to", QDIR)


def reference_answers(qa: dict) -> list[str]:
    golds = []
    for a in qa.get("answers", []):
        ans = a["answer"]
        if ans.get("unanswerable"):
            golds.append("Unanswerable")
        elif ans.get("extractive_spans"):
            golds.append(" ".join(ans["extractive_spans"]))
        elif ans.get("yes_no") is not None:
            golds.append("Yes" if ans["yes_no"] else "No")
        elif ans.get("free_form_answer"):
            golds.append(ans["free_form_answer"])
    return golds


def paper_to_document(pid: str, paper: dict) -> Document:
    parts = [paper.get("title", ""), "Abstract", paper.get("abstract", "")]
    for sec in paper.get("full_text", []):
        parts.append(sec.get("section_name") or "")
        parts.extend(p for p in sec.get("paragraphs", []) if p)
    n_sec = max(1, len(paper.get("full_text", [])))
    return Document("\n\n".join(parts), title=paper.get("title", ""), num_sections=n_sec,
                    doc_id=pid)


def load(split: str = "train", max_papers: int | None = None) -> list[dict]:
    """Returns [{paper_id, doc: Document, questions: [{question_id, question, golds}]}]."""
    download()
    fname = {"train": "qasper-train-v0.3.json", "dev": "qasper-dev-v0.3.json"}[split]
    with open(QDIR / fname) as f:
        raw = json.load(f)
    papers = []
    for pid, paper in raw.items():
        qs = []
        for qa in paper.get("qas", []):
            golds = reference_answers(qa)
            if golds:
                qs.append({"question_id": qa["question_id"], "question": qa["question"],
                           "golds": golds})
        if qs and paper.get("full_text"):
            papers.append({"paper_id": pid, "doc": paper_to_document(pid, paper),
                           "questions": qs})
        if max_papers and len(papers) >= max_papers:
            break
    return papers
