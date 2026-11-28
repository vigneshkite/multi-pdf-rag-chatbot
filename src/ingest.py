"""Document ingestion for PDF, DOCX and TXT sources with page/file metadata."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_documents(data_folder: str | Path) -> list[Document]:
    folder = Path(data_folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder does not exist: {folder}")
    documents: list[Document] = []
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"No PDF, DOCX or TXT files found in '{folder}'.")

    for path in files:
        if path.suffix.lower() == ".pdf":
            loaded = PyPDFLoader(str(path)).load()
        elif path.suffix.lower() == ".docx":
            try:
                from docx import Document as DocxDocument
            except ImportError as exc:
                raise RuntimeError("Install python-docx to ingest DOCX files.") from exc
            doc = DocxDocument(str(path))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            loaded = [Document(page_content=text, metadata={"page": 1})] if text.strip() else []
        else:
            loaded = TextLoader(str(path), autodetect_encoding=True).load()

        for item in loaded:
            item.metadata.update({"source": path.name, "file_type": path.suffix.lower().lstrip(".")})
            if path.suffix.lower() == ".pdf":
                item.metadata["page"] = int(item.metadata.get("page", 0)) + 1
            else:
                item.metadata.setdefault("page", 1)
            if item.page_content.strip():
                documents.append(item)

    if not documents:
        raise ValueError("The uploaded documents contained no extractable text.")
    return documents


def split_documents(
    documents: Iterable[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
) -> list[Document]:
    if chunk_size < 200:
        raise ValueError("chunk_size must be at least 200 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(list(documents))
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index
        chunk.metadata["content_hash"] = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()[:16]
    return chunks


def ingest_documents(data_folder: str | Path, chunk_size: int = 1000, chunk_overlap: int = 180) -> list[Document]:
    return split_documents(load_documents(data_folder), chunk_size, chunk_overlap)


# Backwards-compatible name used by the original app and scripts.
def ingest_pdfs(data_folder: str = "data") -> list[Document]:
    return ingest_documents(data_folder)


if __name__ == "__main__":
    chunks = ingest_documents(Path(__file__).resolve().parent.parent / "data")
    print(f"Created {len(chunks)} chunks.")
    print(chunks[0].metadata)
