"""Persistent Chroma storage and hybrid semantic/keyword retrieval."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.retrievers import EnsembleRetriever

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def get_embeddings_model():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY is missing. Add it to the project .env file.")
    return GoogleGenerativeAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"),
        google_api_key=api_key,
    )


def build_vector_store(
    chunks: list[Document],
    persist_directory: str | Path = ROOT / "chroma_db",
    collection_name: str = "multi_pdf_rag",
) -> Chroma:
    if not chunks:
        raise ValueError("Cannot create a vector store from an empty chunk list.")
    store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings_model(),
        persist_directory=str(persist_directory),
        collection_name=collection_name,
    )
    return store


def load_existing_vector_store(
    persist_directory: str | Path = ROOT / "chroma_db",
    collection_name: str = "multi_pdf_rag",
) -> Chroma:
    if not Path(persist_directory).exists():
        raise FileNotFoundError(f"Vector store not found: {persist_directory}")
    return Chroma(
        persist_directory=str(persist_directory),
        embedding_function=get_embeddings_model(),
        collection_name=collection_name,
    )


def build_bm25_retriever(chunks: list[Document], k: int = 8) -> BM25Retriever:
    if not chunks:
        raise ValueError("BM25 requires at least one document chunk.")
    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = k
    return retriever


def build_hybrid_retriever(
    chunks: list[Document],
    vector_store: Chroma,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
    k: int = 8,
    use_mmr: bool = True,
) -> EnsembleRetriever:
    if not 0 <= vector_weight <= 1 or not 0 <= bm25_weight <= 1:
        raise ValueError("Retriever weights must be between 0 and 1.")
    total = vector_weight + bm25_weight
    if total == 0:
        raise ValueError("At least one retriever weight must be positive.")
    weights = [vector_weight / total, bm25_weight / total]

    search_kwargs = {"k": k}
    if use_mmr:
        search_kwargs = {"k": k, "fetch_k": max(k * 3, 20), "lambda_mult": 0.65}
    vector_retriever = vector_store.as_retriever(
        search_type="mmr" if use_mmr else "similarity",
        search_kwargs=search_kwargs,
    )
    keyword_retriever = build_bm25_retriever(chunks, k=k)
    return EnsembleRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        weights=weights,
        id_key="content_hash",
    )
