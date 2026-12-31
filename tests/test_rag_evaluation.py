
import pytest

from rag.evaluate_retrieval import (
    calculate_retrieval_metrics,
    evaluate_questions,
)


def test_calculates_retrieval_metrics():

    retrieved = [
        "chunk_A",
        "chunk_B",
        "chunk_C",
        "chunk_D",
        "chunk_E",
    ]

    expected = [
        "chunk_B",
        "chunk_D",
        "chunk_F",
        "chunk_G",
    ]

    result = calculate_retrieval_metrics(
        retrieved_chunk_ids=retrieved,
        expected_chunk_ids=expected,
        k=5,
    )

    assert result["hit_rate_at_k"] == 1.0

    assert result["recall_at_k"] == 0.5

    assert result["precision_at_k"] == 0.4

    assert result["relevant_retrieved_count"] == 2


def test_returns_zero_when_no_relevant_chunks_are_retrieved():

    result = calculate_retrieval_metrics(
        retrieved_chunk_ids=[
            "chunk_A",
            "chunk_B",
            "chunk_C",
        ],
        expected_chunk_ids=[
            "chunk_X",
            "chunk_Y",
        ],
        k=5,
    )

    assert result["hit_rate_at_k"] == 0.0
    assert result["recall_at_k"] == 0.0
    assert result["precision_at_k"] == 0.0


def test_rejects_invalid_k():

    with pytest.raises(ValueError):

        calculate_retrieval_metrics(
            retrieved_chunk_ids=["chunk_A"],
            expected_chunk_ids=["chunk_A"],
            k=0,
        )


def test_rejects_empty_relevance_labels():

    with pytest.raises(ValueError):

        calculate_retrieval_metrics(
            retrieved_chunk_ids=["chunk_A"],
            expected_chunk_ids=[],
            k=5,
        )


def test_evaluates_multiple_questions_and_averages_metrics():

    questions = [
        {
            "question_id": "Q01",
            "category": "test",
            "question": "First question",
            "expected_source_ids": ["source_A"],
            "expected_chunk_ids": ["chunk_A", "chunk_B"],
        },
        {
            "question_id": "Q02",
            "category": "test",
            "question": "Second question",
            "expected_source_ids": ["source_B"],
            "expected_chunk_ids": ["chunk_X"],
        },
    ]

    def fake_retriever(
        query,
        model,
        collection,
        top_k,
    ):

        assert model == "fake-model"
        assert collection == "fake-collection"
        assert top_k == 2

        if query == "First question":

            return [
                {"chunk_id": "chunk_A"},
                {"chunk_id": "chunk_C"},
            ]

        return [
            {"chunk_id": "chunk_Y"},
            {"chunk_id": "chunk_Z"},
        ]

    result = evaluate_questions(
        questions=questions,
        model="fake-model",
        collection="fake-collection",
        top_k=2,
        retriever=fake_retriever,
    )

    assert result["question_count"] == 2

    assert result["hit_rate_at_k"] == 0.5

    assert result["mean_recall_at_k"] == 0.25

    assert result["mean_precision_at_k"] == 0.25

    assert len(result["per_question"]) == 2


def test_rejects_duplicate_retrieved_chunks():

    with pytest.raises(ValueError):

        calculate_retrieval_metrics(
            retrieved_chunk_ids=[
                "chunk_A",
                "chunk_A",
            ],
            expected_chunk_ids=["chunk_A"],
            k=2,
        )
