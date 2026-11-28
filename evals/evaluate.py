"""Evaluate a prepared RAG dataset with RAGAS (0.2.x compatibility API).

Edit eval_dataset.json so each question has a ground_truth from your documents.
Run from the repository root: python -m evals.evaluate
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main():
    dataset_path = ROOT / "evals" / "eval_dataset.json"
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not cases or any("ground_truth" not in row for row in cases):
        raise ValueError("Add at least one question and a ground_truth to evals/eval_dataset.json.")

    from src.ingest import ingest_documents
    from src.retrieval import build_vector_store, build_hybrid_retriever
    from src.rag_chain import ConversationalRAGChain

    chunks = ingest_documents(ROOT / "data")
    store = build_vector_store(chunks, ROOT / "chroma_db_eval")
    chain = ConversationalRAGChain(build_hybrid_retriever(chunks, store))
    questions, answers, contexts, references = [], [], [], []
    for case in cases:
        result = chain.ask(case["question"])
        questions.append(case["question"])
        answers.append(result["answer"])
        contexts.append([doc.page_content for doc in result["retrieved_documents"]])
        references.append(case["ground_truth"])

    data = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": references,
    })
    evaluator_llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0)
    evaluator_embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"))
    result = evaluate(
        data,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    output = ROOT / "evals" / "results.csv"
    result.to_pandas().to_csv(output, index=False)
    print(result)
    print(f"Saved evaluation results to {output}")


if __name__ == "__main__":
    main()
