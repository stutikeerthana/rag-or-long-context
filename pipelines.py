"""
The two answering routes.

RAG          : retrieve top-k chunks -> LLM answers from those chunks only
Long Context : send the (whole) document -> LLM answers
"""
import time

import config
import llm
from document import Document
from retriever import Retriever


def run_rag(doc: Document, question: str, retriever: Retriever | None = None,
            k: int = config.TOP_K) -> dict:
    t0 = time.perf_counter()
    retriever = retriever or Retriever(doc.chunks)
    hits, _ = retriever.search(question, k)
    # keep chunks in document order so the context reads naturally
    hits_sorted = sorted(hits, key=lambda h: h[0])
    context = "\n\n".join(f"[Chunk {i}]\n{txt}" for i, _, txt in hits_sorted)
    retrieval_time = time.perf_counter() - t0

    out = llm.generate(context, question)
    out["latency_s"] = round(out["latency_s"] + retrieval_time, 3)
    out["route"] = "RAG"
    out["retrieved"] = [{"chunk_id": i, "score": round(s, 3), "text": t} for i, s, t in hits]
    return out


def fit_to_context(text: str) -> tuple[str, bool]:
    """Truncate the document if it doesn't fit the model's context window."""
    budget_tokens = config.CONTEXT_WINDOW - config.MAX_OUTPUT_TOKENS - 500
    if llm.approx_tokens(text) <= budget_tokens:
        return text, False
    return text[: budget_tokens * 4], True


def run_lc(doc: Document, question: str) -> dict:
    context, truncated = fit_to_context(doc.text)
    out = llm.generate(context, question)
    out["route"] = "LC"
    out["truncated"] = truncated or out.get("hard_truncated", False)
    return out
