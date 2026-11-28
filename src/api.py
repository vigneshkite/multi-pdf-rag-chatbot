"""Optional FastAPI service exposing the RAG pipeline over HTTP."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

try:
    from .ingest import ingest_documents, SUPPORTED_EXTENSIONS
    from .retrieval import build_vector_store, build_hybrid_retriever
    from .rag_chain import ConversationalRAGChain
except ImportError:
    from ingest import ingest_documents, SUPPORTED_EXTENSIONS
    from retrieval import build_vector_store, build_hybrid_retriever
    from rag_chain import ConversationalRAGChain

ROOT = Path(__file__).resolve().parent.parent
API_STORE = ROOT / "chroma_db_api"

app = FastAPI(title="Multi-PDF RAG API", version="2.0.0", description="Document-grounded question answering API")
_chain: ConversationalRAGChain | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok", "knowledge_base_ready": _chain is not None}


@app.post("/documents")
async def upload_documents(files: list[UploadFile] = File(...)):
    global _chain
    if not files:
        raise HTTPException(400, "Upload at least one document.")
    with tempfile.TemporaryDirectory(prefix="rag_upload_") as temp_dir:
        root = Path(temp_dir)
        for file in files:
            suffix = Path(file.filename or "").suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                raise HTTPException(400, f"Unsupported file type: {suffix}")
            content = await file.read()
            if len(content) > 20 * 1024 * 1024:
                raise HTTPException(413, f"{file.filename} exceeds the 20 MB limit.")
            (root / Path(file.filename or "document").name).write_bytes(content)
        try:
            chunks = ingest_documents(root)
            API_STORE.mkdir(parents=True, exist_ok=True)
            store = build_vector_store(chunks, persist_directory=API_STORE / "active")
            _chain = ConversationalRAGChain(build_hybrid_retriever(chunks, store))
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc
    return {"indexed_files": [f.filename for f in files], "chunk_count": len(chunks)}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if _chain is None:
        raise HTTPException(409, "Upload and index documents before querying.")
    try:
        result = _chain.ask(request.question)
        return QueryResponse(answer=result["answer"], sources=result["sources"])
    except Exception as exc:
        raise HTTPException(500, "RAG query failed. Check server logs and provider configuration.") from exc


@app.delete("/conversation")
def clear_conversation():
    if _chain is not None:
        _chain.reset_memory()
    return {"status": "conversation_cleared"}
