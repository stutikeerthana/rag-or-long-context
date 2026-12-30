"""
Retriever used by RAG and by feature extraction.
Semantic embeddings (sentence-transformers MiniLM) with a TF-IDF fallback.
"""
import numpy as np

import config

_st_model = None


def _get_st_model():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _st_model


class Retriever:
    """Index the chunks of ONE document, then search it with questions."""

    def __init__(self, chunks: list[str], method: str = config.EMBEDDER):
        self.chunks = chunks
        self.method = method
        if method == "minilm":
            try:
                model = _get_st_model()
                self.emb = model.encode(chunks, normalize_embeddings=True,
                                        batch_size=32, show_progress_bar=False)
            except Exception as e:  # no internet / not installed -> fallback
                print(f"[retriever] MiniLM unavailable ({e}); falling back to TF-IDF")
                self.method = "tfidf"
        if self.method == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
            m = self.vec.fit_transform(chunks)
            self.emb = m

    def scores(self, question: str) -> np.ndarray:
        """Cosine similarity of the question with every chunk."""
        if self.method == "minilm":
            q = _get_st_model().encode([question], normalize_embeddings=True,
                                       show_progress_bar=False)[0]
            return self.emb @ q
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(self.vec.transform([question]), self.emb)[0]

    def search(self, question: str, k: int = config.TOP_K):
        s = self.scores(question)
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i]), self.chunks[i]) for i in order], s

    # ---- sentence-level similarity (used by the semantic evidence features) ----
    def _embed(self, texts: list[str]):
        if self.method == "minilm":
            return _get_st_model().encode(texts, normalize_embeddings=True, batch_size=64,
                                          show_progress_bar=False)
        return self.vec.transform(texts)

    def _sims(self, question: str, mat) -> np.ndarray:
        if mat is None or mat.shape[0] == 0:
            return np.zeros(0)
        if self.method == "minilm":
            return mat @ self._embed([question])[0]
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(self.vec.transform([question]), mat)[0]

    def sentence_sims(self, question: str, sentences: list[str]) -> np.ndarray:
        """Similarity of the question with each of the given sentences."""
        if not sentences:
            return np.zeros(0)
        return self._sims(question, self._embed(sentences))

    def doc_sentence_sims(self, question: str, doc_sentences: list[str]) -> np.ndarray:
        """Same, for all sentences of the whole document (embedded once and cached)."""
        if not hasattr(self, "_doc_sent_emb"):
            self._doc_sent_emb = self._embed(doc_sentences) if doc_sentences else None
        return self._sims(question, self._doc_sent_emb)
