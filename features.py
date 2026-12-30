"""
Feature extraction for the router.

IMPORTANT: every feature is computed BEFORE any answer is generated, using only
the document and the question (+ cheap retrieval). The reference answer is never
used here - otherwise the router would be cheating.

30 features in 6 groups (see FEATURE_GROUPS).
"""
import re

import numpy as np

import config
import llm
from document import Document
from retriever import Retriever

STOPWORDS = set("""a an the of in on at to for from by with and or is are was were be been
being do does did what which who whom whose when where why how that this these those it its
their they them we our you your he she his her as about into than then there here can could
would should will shall may might must has have had not no yes if any all each paper authors
author use used using""".split())

QUESTION_TYPES = ["what", "how", "which", "why", "yesno", "other"]
YESNO_START = ("is", "are", "do", "does", "did", "was", "were", "can", "could", "has",
               "have", "had", "will", "would", "should")
MULTIHOP_CUES = ["and", "compare", "comparison", "difference", "differ", "between", "both",
                 "versus", "vs", "relationship", "relate", "impact", "effect", "all",
                 "each", "overall", "summar", "list", "whole", "across"]

# Feature groups (used for the ablation study). Order defines the feature vector.
FEATURE_GROUPS = {
    "document":  ["doc_tokens", "log_doc_tokens", "num_sections", "num_chunks"],
    "question":  ["question_tokens", "num_keywords",
                  *[f"qtype_{t}" for t in QUESTION_TYPES], "multihop_score"],
    "retrieval": ["top1_sim", "top2_sim", "mean_topk_sim", "sim_gap", "sim_std_all"],
    "coverage":  ["evidence_coverage", "doc_keyword_coverage", "coverage_gap"],
    "semantic":  ["best_sent_sim_retrieved", "best_sent_sim_doc", "semantic_gap",
                  "chunk_spread", "n_strong_chunks"],
    "cost":      ["context_fit", "est_rag_cost", "est_lc_cost", "cost_ratio"],
}
FEATURE_NAMES = [f for group in FEATURE_GROUPS.values() for f in group]


def keywords(text: str) -> list[str]:
    toks = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]+", text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 2]


def question_type(q: str) -> str:
    first = q.strip().lower().split()[0] if q.strip() else ""
    if first in ("what", "how", "which", "why"):
        return first
    if first in YESNO_START:
        return "yesno"
    return "other"


def split_sentences(text: str, max_sentences: int = 1500) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)]
    return [s for s in sents if len(s.split()) >= 5][:max_sentences]


def extract_features(doc: Document, question: str, retriever: Retriever | None = None,
                     k: int = config.TOP_K) -> dict:
    retriever = retriever or Retriever(doc.chunks)
    hits, all_scores = retriever.search(question, k)
    top = [s for _, s, _ in hits]

    # --- coverage (lexical) ---
    doc_tokens = llm.approx_tokens(doc.text)
    q_kw = set(keywords(question))
    retrieved_text = " ".join(t for _, _, t in hits).lower()
    doc_lower = doc.text.lower()
    ev_cov = (sum(1 for w in q_kw if w in retrieved_text) / len(q_kw)) if q_kw else 0.0
    doc_cov = (sum(1 for w in q_kw if w in doc_lower) / len(q_kw)) if q_kw else 0.0

    # --- semantic evidence (sentence level) ---
    # Best-matching sentence inside the retrieved chunks vs in the whole paper:
    # a big gap means RAG's chunks missed the most relevant sentence.
    ret_sents = split_sentences(" ".join(t for _, _, t in hits), max_sentences=300)
    s_ret = retriever.sentence_sims(question, ret_sents)
    s_doc = retriever.doc_sentence_sims(question, split_sentences(doc.text))
    best_ret = float(s_ret.max()) if len(s_ret) else 0.0
    best_doc = float(s_doc.max()) if len(s_doc) else 0.0
    # Where are the top chunks? Spread across the paper -> evidence is scattered.
    idx = [i for i, _, _ in hits]
    spread = (max(idx) - min(idx)) / max(1, len(doc.chunks) - 1) if idx else 0.0
    n_strong = int(np.sum(all_scores >= (top[0] - 0.05))) if top else 0

    # --- question ---
    q_lower = question.lower()
    multihop = sum(1 for cue in MULTIHOP_CUES if re.search(rf"\b{cue}", q_lower))
    qtok = llm.approx_tokens(question)
    qt = question_type(question)

    # --- cost ---
    rag_in = sum(llm.approx_tokens(t) for _, _, t in hits) + qtok + 150
    lc_in = min(doc_tokens, config.CONTEXT_WINDOW) + qtok + 150
    est_rag = llm.estimate_cost(rag_in, 30)
    est_lc = llm.estimate_cost(lc_in, 30)

    f = {
        "doc_tokens": doc_tokens,
        "log_doc_tokens": float(np.log1p(doc_tokens)),
        "num_sections": doc.num_sections,
        "num_chunks": len(doc.chunks),
        "question_tokens": qtok,
        "num_keywords": len(q_kw),
        **{f"qtype_{t}": int(qt == t) for t in QUESTION_TYPES},
        "multihop_score": multihop,
        "top1_sim": top[0] if top else 0.0,
        "top2_sim": top[1] if len(top) > 1 else 0.0,
        "mean_topk_sim": float(np.mean(top)) if top else 0.0,
        "sim_gap": (top[0] - top[1]) if len(top) > 1 else 0.0,
        "sim_std_all": float(np.std(all_scores)) if len(all_scores) else 0.0,
        "evidence_coverage": ev_cov,
        "doc_keyword_coverage": doc_cov,
        "coverage_gap": doc_cov - ev_cov,
        "best_sent_sim_retrieved": best_ret,
        "best_sent_sim_doc": best_doc,
        "semantic_gap": best_doc - best_ret,
        "chunk_spread": spread,
        "n_strong_chunks": n_strong,
        "context_fit": doc_tokens / config.CONTEXT_WINDOW,
        "est_rag_cost": est_rag,
        "est_lc_cost": est_lc,
        "cost_ratio": est_lc / max(est_rag, 1e-12),
    }
    return {k_: float(f[k_]) for k_ in FEATURE_NAMES}
