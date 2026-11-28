"""Streamlit front end for the multi-format conversational RAG application."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ingest import ingest_documents, SUPPORTED_EXTENSIONS
from retrieval import build_vector_store, build_hybrid_retriever
from rag_chain import ConversationalRAGChain

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STORE_ROOT = ROOT / "chroma_db"
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Document Intelligence | RAG", page_icon="📚", layout="wide")


def init_state():
    defaults = {"rag_chain": None, "messages": [], "processed_files": [], "corpus_id": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_uploads(files):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for uploaded in files:
        suffix = Path(uploaded.name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {suffix}")
        # Keep user-provided display name in metadata, but avoid path traversal.
        safe_name = Path(uploaded.name).name
        target = DATA_DIR / safe_name
        target.write_bytes(uploaded.getvalue())
        saved.append(safe_name)
    return saved


def build_pipeline():
    chunks = ingest_documents(DATA_DIR)
    digest = hashlib.sha256("".join(sorted(d.metadata.get("content_hash", "") for d in chunks)).encode()).hexdigest()[:16]
    store_dir = STORE_ROOT / digest
    if store_dir.exists():
        from retrieval import load_existing_vector_store
        vector_store = load_existing_vector_store(store_dir)
    else:
        vector_store = build_vector_store(chunks, persist_directory=store_dir)
    retriever = build_hybrid_retriever(chunks, vector_store, k=8, use_mmr=True)
    return ConversationalRAGChain(retriever), digest, chunks


def main():
    init_state()
    st.title("📚 Document Intelligence")
    st.caption("Multi-format RAG · Hybrid search · MMR · Cross-encoder re-ranking · Grounded citations")

    with st.sidebar:
        st.header("Knowledge base")
        uploads = st.file_uploader(
            "Add documents",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="PDF, Word and plain-text documents are supported.",
        )
        if st.button("Build / refresh knowledge base", type="primary", use_container_width=True):
            if not uploads:
                st.warning("Choose at least one document first.")
            else:
                try:
                    with st.spinner("Saving documents and building the retrieval index…"):
                        names = save_uploads(uploads)
                        chain, corpus_id, chunks = build_pipeline()
                    st.session_state.rag_chain = chain
                    st.session_state.processed_files = names
                    st.session_state.corpus_id = corpus_id
                    st.session_state.messages = []
                    st.success(f"Indexed {len(names)} file(s) into {len(chunks)} chunks.")
                except Exception as exc:
                    st.error(f"Could not build the knowledge base: {exc}")

        if st.session_state.processed_files:
            st.divider()
            st.subheader("Indexed documents")
            for name in st.session_state.processed_files:
                st.caption(f"📄 {name}")
            st.caption(f"Corpus ID: {st.session_state.corpus_id}")
            if st.button("Clear conversation", use_container_width=True):
                st.session_state.messages = []
                st.session_state.rag_chain.reset_memory()
                st.rerun()

    if st.session_state.rag_chain is None:
        st.info("Upload documents in the sidebar, then build your knowledge base to start chatting.")
        with st.expander("What this app supports"):
            st.markdown("- PDF, DOCX and TXT ingestion\n- Page/file-level source metadata\n- Semantic + BM25 hybrid retrieval with reciprocal-rank fusion\n- MMR diversity and cross-encoder re-ranking\n- Follow-up question rewriting and source-grounded answers")
        return

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources and retrieval details"):
                    st.dataframe(msg["sources"], use_container_width=True, hide_index=True)

    question = st.chat_input("Ask something about your documents…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating a grounded answer…"):
                try:
                    result = st.session_state.rag_chain.ask(question)
                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("Sources and retrieval details"):
                            st.dataframe(result["sources"], use_container_width=True, hide_index=True)
                    st.session_state.messages.append({
                        "role": "assistant", "content": result["answer"], "sources": result["sources"]
                    })
                except Exception as exc:
                    st.error(f"Request failed: {exc}")
                    st.session_state.messages.append({
                        "role": "assistant", "content": f"Request failed: {exc}", "sources": []
                    })


if __name__ == "__main__":
    main()
