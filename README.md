# Multi-PDF RAG Chatbot — Production Upgrade

A conversational document QA application built with Gemini, LangChain, ChromaDB, BM25 and cross-encoder re-ranking. Supports PDF, DOCX and TXT, a Streamlit UI, an optional FastAPI service, automated tests, RAGAS evaluation and Docker deployment.

## Architecture

```text
PDF / DOCX / TXT -> metadata-aware chunking
                         |
          +--------------+--------------+
          |                             |
    Gemini embeddings              BM25 keywords
          |                             |
       Chroma + MMR              keyword retrieval
          +--------------+--------------+
                         |
             Weighted rank fusion
                         |
             Cross-encoder reranking
                         |
           History-aware query rewrite
                         |
              Gemini grounded answer
                         |
                Answer + citations
```

## Features

- PDF, DOCX and TXT ingestion with source/page metadata.
- Hybrid semantic + BM25 retrieval using weighted reciprocal-rank fusion.
- MMR retrieval for greater context diversity.
- Lazy-loaded cross-encoder re-ranking with a safe fallback.
- Follow-up question rewriting and bounded conversational history.
- Grounded-answer prompt that treats retrieved text as untrusted data and abstains when evidence is missing.
- Persistent Chroma indexes keyed by corpus content fingerprint.
- Streamlit UI and optional FastAPI endpoints.
- RAGAS evaluation scaffold, pytest tests, Docker Compose and GitHub Actions CI.

## Quick start

Python 3.11 is recommended.

```bash
git clone https://github.com/vigneshkite/multi-pdf-rag-chatbot.git
cd multi-pdf-rag-chatbot
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create a root-level `.env`:

```env
GOOGLE_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=models/gemini-embedding-001
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

Upload files in the sidebar or place them in `data/`. Supported extensions: `.pdf`, `.docx`, `.txt`.

Start Streamlit:

```bash
streamlit run src/app.py
```

## FastAPI

```bash
uvicorn src.api:app --reload
```

- `GET /health` — service status
- `POST /documents` — multipart upload of documents
- `POST /query` — JSON body: `{"question":"What is the key finding?"}`
- `DELETE /conversation` — clear conversation history

Interactive docs: `http://localhost:8000/docs`.

## RAGAS evaluation

Install the optional evaluation dependencies separately (RAGAS API versions evolve independently from LangChain):

```bash
pip install -r evals/requirements.txt
```

Add representative questions and verified ground-truth answers to `evals/eval_dataset.json`, ensure source files are in `data/`, then run:

```bash
python -m evals.evaluate
```

The evaluation runner reports faithfulness, answer relevancy, context precision and context recall. It calls Gemini and may incur API usage. Review evaluation failures manually; scores are diagnostic, not proof of correctness.

## Tests

```bash
pytest -q
```

## Docker

Create `.env`, then:

```bash
docker compose up --build
```

Streamlit: `http://localhost:8501`; API: `http://localhost:8000/docs`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | required | Gemini authentication |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Generation and query rewrite |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embeddings |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local reranker |

## Operational notes

- Never commit `.env`, API keys, private PDFs or vector databases.
- First reranker use downloads model weights and needs extra RAM/disk.
- Scanned PDFs require OCR before ingestion; this version extracts embedded text only.
- The FastAPI sample holds one in-memory knowledge base per process. A multi-tenant production deployment still needs authentication, tenant-isolated indexes, durable storage, background ingestion and rate limiting.
- The current Streamlit UI is a single-user local workflow; deploy with appropriate secrets and storage controls before exposing it publicly.

## Layout

```text
src/                 # ingestion, retrieval, reranking, RAG chain, UI and API
evals/               # evaluation runner and dataset
tests/               # automated tests
docker/              # Dockerfile
.github/workflows/   # CI
data/                # local source documents (gitignored)
chroma_db/           # persisted indexes (gitignored)
```
