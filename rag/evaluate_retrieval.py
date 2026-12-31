
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from rag.query_vector_store import QUESTIONS_FILE, retrieve


def load_evaluation_questions(
    path: Path = QUESTIONS_FILE,
) -> list[dict[str, Any]]:
    """
    Load the manually labelled retrieval evaluation dataset.
    """

    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    questions = data.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Evaluation dataset must contain questions."
        )

    question_ids = set()

    for question in questions:

        required_fields = (
            "question_id",
            "question",
            "expected_source_ids",
            "expected_chunk_ids",
        )

        missing = [
            field
            for field in required_fields
            if field not in question
        ]

        if missing:
            raise ValueError(
                f"Evaluation question is missing fields: {missing}"
            )

        question_id = question["question_id"]

        if not isinstance(question_id, str) or not question_id:
            raise ValueError("Invalid question ID.")

        if question_id in question_ids:
            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        question_ids.add(question_id)

        if not isinstance(question["question"], str):
            raise ValueError(
                f"{question_id}: Invalid question text."
            )

        expected = question["expected_chunk_ids"]

        if not isinstance(expected, list) or not expected:
            raise ValueError(
                f"{question_id}: Expected chunks cannot be empty."
            )

        if len(expected) != len(set(expected)):
            raise ValueError(
                f"{question_id}: Duplicate expected chunk IDs."
            )

        if not all(
            isinstance(chunk_id, str) and chunk_id
            for chunk_id in expected
        ):
            raise ValueError(
                f"{question_id}: Invalid expected chunk ID."
            )

    return questions


def calculate_retrieval_metrics(
    retrieved_chunk_ids: Sequence[str],
    expected_chunk_ids: Sequence[str],
    k: int,
) -> dict[str, Any]:
    """
    Calculate Hit Rate@K, Recall@K and Precision@K
    for one evaluation question.

    Precision@K uses K as its denominator.
    """

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("K must be a positive integer.")

    if isinstance(retrieved_chunk_ids, (str, bytes)):
        raise TypeError(
            "Retrieved chunk IDs must be a sequence."
        )

    if isinstance(expected_chunk_ids, (str, bytes)):
        raise TypeError(
            "Expected chunk IDs must be a sequence."
        )

    retrieved = list(retrieved_chunk_ids)[:k]
    expected = set(expected_chunk_ids)

    if not expected:
        raise ValueError(
            "Expected relevant chunk IDs cannot be empty."
        )

    if not all(
        isinstance(chunk_id, str) and chunk_id
        for chunk_id in retrieved
    ):
        raise ValueError("Invalid retrieved chunk ID.")

    if not all(
        isinstance(chunk_id, str) and chunk_id
        for chunk_id in expected
    ):
        raise ValueError("Invalid expected chunk ID.")

    if len(retrieved) != len(set(retrieved)):
        raise ValueError(
            "Retrieved chunk IDs contain duplicates."
        )

    relevant_retrieved = [
        chunk_id
        for chunk_id in retrieved
        if chunk_id in expected
    ]

    relevant_count = len(relevant_retrieved)

    return {
        "hit_rate_at_k": (
            1.0 if relevant_count > 0 else 0.0
        ),

        "recall_at_k": (
            relevant_count / len(expected)
        ),

        "precision_at_k": (
            relevant_count / k
        ),

        "relevant_retrieved_count": relevant_count,

        "expected_relevant_count": len(expected),

        "relevant_retrieved_chunk_ids": relevant_retrieved,
    }


def evaluate_questions(
    questions: Sequence[Mapping[str, Any]],
    model: Any,
    collection: Any,
    top_k: int = 5,
    retriever: Callable[..., Sequence[Mapping[str, Any]]] = retrieve,
) -> dict[str, Any]:
    """
    Evaluate retrieval over multiple labelled questions.

    The embedding model and ChromaDB collection are reused.
    """

    if not questions:
        raise ValueError(
            "At least one evaluation question is required."
        )

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("Top-K must be a positive integer.")

    question_results = []

    for question in questions:

        hits = retriever(
            query=question["question"],
            model=model,
            collection=collection,
            top_k=top_k,
        )

        retrieved_ids = [
            hit["chunk_id"]
            for hit in hits
        ]

        metrics = calculate_retrieval_metrics(
            retrieved_chunk_ids=retrieved_ids,
            expected_chunk_ids=question["expected_chunk_ids"],
            k=top_k,
        )

        question_results.append({
            "question_id": question["question_id"],
            "category": question.get("category"),
            "question": question["question"],
            "expected_source_ids": question["expected_source_ids"],
            "retrieved_chunk_ids": retrieved_ids,
            **metrics,
        })

    # Macro-average: every question receives equal weight.
    summary = {
        "top_k": top_k,

        "question_count": len(question_results),

        "hit_rate_at_k": round(
            mean(
                item["hit_rate_at_k"]
                for item in question_results
            ),
            4,
        ),

        "mean_recall_at_k": round(
            mean(
                item["recall_at_k"]
                for item in question_results
            ),
            4,
        ),

        "mean_precision_at_k": round(
            mean(
                item["precision_at_k"]
                for item in question_results
            ),
            4,
        ),

        "per_question": question_results,
    }

    return summary

def main():
    """
    Evaluate all labelled questions against the existing
    persistent ChromaDB collection using the current Top-5 setup.
    """

    from rag.query_vector_store import (
        COLLECTION_NAME,
        MODEL_NAME,
        RAG_DIR,
        load_retrieval_resources,
    )

    questions = load_evaluation_questions()

    print("Evaluation questions:", len(questions))
    print("Loading existing RAG resources...")

    model, client, collection = load_retrieval_resources()

    print("ChromaDB records:", collection.count())
    print("Embedding model:", MODEL_NAME)

    top_k = 5

    print("\nRunning retrieval evaluation...")

    results = evaluate_questions(
        questions=questions,
        model=model,
        collection=collection,
        top_k=top_k,
    )

    # Read the actual chunking configuration.
    chunks_file = (
        RAG_DIR / "corpus" / "chunks" / "chunks.json"
    )

    with chunks_file.open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        chunk_data = json.load(file)

    output = {
        "evaluation_dataset": "questions.json",
        "evaluation_version": "0.2.0",
        "embedding_model": MODEL_NAME,
        "collection_name": COLLECTION_NAME,
        "collection_count": collection.count(),

        "chunking_configuration": {
            "max_characters": (
                chunk_data["chunk_size_characters"]
            ),
            "overlap_characters": (
                chunk_data["overlap_characters"]
            ),
            "max_tokens": chunk_data["max_tokens"],
        },

        "top_k": top_k,

        "metrics": {
            "hit_rate_at_k": results["hit_rate_at_k"],
            "mean_recall_at_k": results["mean_recall_at_k"],
            "mean_precision_at_k": results["mean_precision_at_k"],
        },

        "per_question": results["per_question"],
    }

    # Save reproducible evaluation results.
    output_dir = (
        RAG_DIR / "evaluation_results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "baseline_top5.json"
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n========== BASELINE METRICS ==========")

    print(
        "Hit Rate@5:",
        output["metrics"]["hit_rate_at_k"],
    )

    print(
        "Recall@5:",
        output["metrics"]["mean_recall_at_k"],
    )

    print(
        "Precision@5:",
        output["metrics"]["mean_precision_at_k"],
    )

    print("\n========== PER-QUESTION RESULTS ==========")

    for item in results["per_question"]:

        print(
            f"\n{item['question_id']} | "
            f"Hit: {item['hit_rate_at_k']:.0f} | "
            f"Recall: {item['recall_at_k']:.2f} | "
            f"Precision: {item['precision_at_k']:.2f}"
        )

        print(
            "Retrieved relevant chunks:",
            item["relevant_retrieved_chunk_ids"],
        )

        missed = (
            set(questions[
                int(item["question_id"][1:]) - 1
            ]["expected_chunk_ids"])
            - set(item["retrieved_chunk_ids"])
        )

        if missed:
            print("Missed relevant chunks:", sorted(missed))

    print("\nEvaluation saved to:", output_path)
    print("\nBASELINE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
