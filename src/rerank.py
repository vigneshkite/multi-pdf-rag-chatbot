"""Lazy cross-encoder re-ranking with an optional lightweight fallback."""
from __future__ import annotations

from langchain_core.documents import Document

_cross_encoder = None


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        model_name = __import__("os").getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        _cross_encoder = CrossEncoder(model_name)
    return _cross_encoder


def rerank_documents(
    query: str,
    documents: list[Document],
    top_n: int = 4,
    *,
    strict: bool = False,
) -> list[Document]:
    if not documents:
        return []
    try:
        model = get_cross_encoder()
        scores = model.predict([(query, doc.page_content) for doc in documents])
        ranked = sorted(zip(documents, scores), key=lambda pair: float(pair[1]), reverse=True)
        result = []
        for doc, score in ranked[:top_n]:
            copied = Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            copied.metadata["rerank_score"] = float(score)
            result.append(copied)
        return result
    except Exception:
        if strict:
            raise
        # Retrieval remains usable if the optional transformer model cannot load.
        return documents[:top_n]
