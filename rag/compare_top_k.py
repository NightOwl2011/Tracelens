
import json

from rag.evaluate_retrieval import (
    evaluate_questions,
    load_evaluation_questions,
)

from rag.query_vector_store import (
    MODEL_NAME,
    COLLECTION_NAME,
    RAG_DIR,
    load_retrieval_resources,
)


TOP_K_VALUES = [3, 5, 7]


def main():

    questions = load_evaluation_questions()

    print("Evaluation questions:", len(questions))
    print("Top-K configurations:", TOP_K_VALUES)

    print("\nLoading existing RAG resources...")

    model, client, collection = load_retrieval_resources()

    print("Embedding model:", MODEL_NAME)
    print("Collection:", COLLECTION_NAME)
    print("Stored chunks:", collection.count())

    configurations = {}

    for top_k in TOP_K_VALUES:

        print(f"\nEvaluating Top-{top_k}...")

        results = evaluate_questions(
            questions=questions,
            model=model,
            collection=collection,
            top_k=top_k,
        )

        configurations[str(top_k)] = {
            "top_k": top_k,
            "metrics": {
                "hit_rate": results["hit_rate_at_k"],
                "recall": results["mean_recall_at_k"],
                "precision": results["mean_precision_at_k"],
            },
            "per_question": results["per_question"],
        }

        print(
            f"Hit Rate@{top_k}: "
            f"{results['hit_rate_at_k']:.4f}"
        )

        print(
            f"Recall@{top_k}: "
            f"{results['mean_recall_at_k']:.4f}"
        )

        print(
            f"Precision@{top_k}: "
            f"{results['mean_precision_at_k']:.4f}"
        )

    output = {
        "experiment": "Baseline Top-K comparison",
        "embedding_model": MODEL_NAME,
        "collection_name": COLLECTION_NAME,
        "collection_count": collection.count(),
        "question_count": len(questions),
        "evaluation_unit": "chunk",
        "chunking_configuration": {
            "max_characters": 800,
            "overlap_characters": 120,
            "max_tokens": 240,
        },
        "configurations": configurations,
    }

    output_dir = RAG_DIR / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "topk_comparison.json"

    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== TOP-K COMPARISON ==========")

    print(
        f"{'Top-K':<10}"
        f"{'Hit Rate':<15}"
        f"{'Recall':<15}"
        f"{'Precision':<15}"
    )

    for key, result in configurations.items():

        metrics = result["metrics"]

        print(
            f"{key:<10}"
            f"{metrics['hit_rate']:<15.4f}"
            f"{metrics['recall']:<15.4f}"
            f"{metrics['precision']:<15.4f}"
        )

    print("\nResults saved to:", output_path)
    print("\nTOP-K EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
