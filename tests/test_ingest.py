from langchain_core.documents import Document
import pytest

from src.ingest import split_documents


def test_split_documents_preserves_metadata():
    docs = [Document(page_content=("A useful sentence. " * 100), metadata={"source": "guide.pdf", "page": 2})]
    chunks = split_documents(docs, chunk_size=300, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "guide.pdf" for c in chunks)
    assert all(c.metadata["page"] == 2 for c in chunks)
    assert all("content_hash" in c.metadata for c in chunks)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_documents([Document(page_content="hello")], chunk_size=200, chunk_overlap=200)
