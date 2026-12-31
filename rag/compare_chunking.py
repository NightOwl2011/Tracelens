
import json
from pathlib import Path
from statistics import mean

import chromadb
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from rag.chunk_documents import (
    MODEL_NAME,
    MAX_TOKENS,
    RAG_DIR,
    CLEANED_DIR,
    MANIFEST_FILE,
    count_tokens,
    extract_sections,
    split_into_chunks,
)

from rag.evaluate_retrieval import load_evaluation_questions
from rag.query_vector_store import retrieve


CONFIGURATIONS = [
    {"name": "small_600_80", "max_chars": 600, "overlap": 80},
    {"name": "baseline_800_120", "max_chars": 800, "overlap": 120},
    {"name": "large_1000_150", "max_chars": 1000, "overlap": 150},
]

TOP_K_VALUES = [3, 5, 7]

COLLECTION_NAME = "tracelens_chunking_experiment"


def generate_experiment_chunks(
    tokenizer,
    max_chars,
    overlap,
):
    """
    Generate chunks in memory using the existing
    TraceLens chunking implementation.

    Does not modify chunks.json.
    """

    manifest = json.loads(
        MANIFEST_FILE.read_text(encoding="utf-8-sig")
    )

    all_chunks = []

    for document in manifest["documents"]:

        source_id = document["source_id"]

        file_path = CLEANED_DIR / document["cleaned_file"]

        text = file_path.read_text(encoding="utf-8")

        sections = extract_sections(text)

        chunk_number = 0

        for section_data in sections:

            section_chunks = split_into_chunks(
                section_data["text"],
                tokenizer,
                max_chars=max_chars,
                overlap_chars=overlap,
                max_tokens=MAX_TOKENS,
            )

            for chunk_text in section_chunks:

                token_count = count_tokens(
                    chunk_text,
                    tokenizer,
                )

                if len(chunk_text) > max_chars:
                    raise ValueError(
                        f"Character limit exceeded: {source_id}"
                    )

                if token_count > MAX_TOKENS:
                    raise ValueError(
                        f"Token limit exceeded: {source_id}"
                    )

                chunk_number += 1

                chunk_id = (
                    f"{source_id}_chunk_{chunk_number:03d}"
                )

                all_chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source_id": source_id,
                        "title": document["title"],
                        "organization": document["organization"],
                        "version": document["version"],
                        "url": document["url"],
                        "section": section_data["section"],
                        "attribution": document["attribution"],
                        "chunk_index": chunk_number,
                        "token_count": token_count,
                    },
                })

    if not all_chunks:
        raise ValueError("No experimental chunks generated.")

    return all_chunks


def build_experiment_collection(
    chunks,
    model,
    experiment_path,
    configuration,
):
    """
    Build an isolated local ChromaDB collection.

    Never modifies the production ChromaDB collection.
    """

    ids = [chunk["id"] for chunk in chunks]
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    print("Generating embeddings:", len(texts))

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=16,
    )

    if embeddings.shape != (len(chunks), 384):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    experiment_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = chromadb.PersistentClient(
        path=str(experiment_path)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": MODEL_NAME,
            "embedding_dimensions": 384,
            "normalized_embeddings": True,
            "max_characters": configuration["max_chars"],
            "overlap_characters": configuration["overlap"],
            "max_tokens": MAX_TOKENS,
        },
        embedding_function=None,
    )

    existing = collection.get(include=[])

    current_ids = set(ids)

    stale_ids = [
        existing_id
        for existing_id in existing["ids"]
        if existing_id not in current_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )

    if collection.count() != len(chunks):
        raise RuntimeError(
            "Experimental ChromaDB record count mismatch."
        )

    return client, collection


def calculate_source_metrics(
    retrieved_source_ids,
    expected_source_ids,
    k,
):
    """
    Calculate source-document-level Hit Rate@K,
    Recall@K and Precision@K.

    Precision denominator is the number of unique
    source documents returned in the top K chunks.
    """

    if k <= 0:
        raise ValueError("K must be positive.")

    expected = set(expected_source_ids)

    if not expected:
        raise ValueError("Expected source labels cannot be empty.")

    retrieved = list(
        dict.fromkeys(retrieved_source_ids)
    )[:k]

    relevant = [
        source_id
        for source_id in retrieved
        if source_id in expected
    ]

    relevant_count = len(relevant)

    return {
        "hit_rate": float(relevant_count > 0),

        "recall": relevant_count / len(expected),

        "precision": (
            relevant_count / len(retrieved)
            if retrieved else 0.0
        ),

        "relevant_sources_retrieved": relevant,

        "retrieved_source_count": len(retrieved),
    }


def evaluate_configuration(
    questions,
    model,
    collection,
):
    """
    Retrieve the maximum Top-K once per question,
    then evaluate its Top-3, Top-5 and Top-7 prefixes.
    """

    max_k = max(TOP_K_VALUES)

    per_k_results = {
        k: []
        for k in TOP_K_VALUES
    }

    for index, question in enumerate(questions, start=1):

        print(
            f"Question {index}/{len(questions)}:",
            question["question_id"],
        )

        hits = retrieve(
            query=question["question"],
            model=model,
            collection=collection,
            top_k=max_k,
        )

        for k in TOP_K_VALUES:

            top_hits = hits[:k]

            retrieved_sources = list(dict.fromkeys(
                hit["metadata"]["source_id"]
                for hit in top_hits
            ))

            metrics = calculate_source_metrics(
                retrieved_source_ids=retrieved_sources,
                expected_source_ids=question["expected_source_ids"],
                k=k,
            )

            per_k_results[k].append({
                "question_id": question["question_id"],
                "category": question["category"],
                "retrieved_chunk_ids": [
                    hit["chunk_id"]
                    for hit in top_hits
                ],
                "retrieved_source_ids": retrieved_sources,
                "expected_source_ids": question["expected_source_ids"],
                "relevant_sources_retrieved": (
                    metrics["relevant_sources_retrieved"]
                ),
                "hit_rate": metrics["hit_rate"],
                "recall": metrics["recall"],
                "precision": metrics["precision"],
            })

    summary = {}

    for k, results in per_k_results.items():

        summary[str(k)] = {
            "metrics": {
                "hit_rate": round(
                    mean(item["hit_rate"] for item in results),
                    4,
                ),
                "recall": round(
                    mean(item["recall"] for item in results),
                    4,
                ),
                "precision": round(
                    mean(item["precision"] for item in results),
                    4,
                ),
            },
            "per_question": results,
        }

    return summary


def main():

    questions = load_evaluation_questions()

    print("Evaluation questions:", len(questions))
    print("Chunking configurations:", len(CONFIGURATIONS))
    print("Top-K values:", TOP_K_VALUES)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\nLoading cached tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )

    print("Loading embedding model on:", device)

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    output = {
        "experiment": "Chunk size and overlap comparison",
        "embedding_model": MODEL_NAME,
        "device": device,
        "evaluation_unit": "source_document",
        "question_count": len(questions),
        "top_k_values": TOP_K_VALUES,
        "max_tokens": MAX_TOKENS,
        "configurations": {},
    }

    output_dir = RAG_DIR / "evaluation_results"
    stores_dir = output_dir / "experimental_stores"

    for configuration in CONFIGURATIONS:

        name = configuration["name"]

        print("\n" + "=" * 65)
        print("CONFIGURATION:", name)

        chunks = generate_experiment_chunks(
            tokenizer=tokenizer,
            max_chars=configuration["max_chars"],
            overlap=configuration["overlap"],
        )

        print("Generated chunks:", len(chunks))

        experiment_path = stores_dir / name

        client, collection = build_experiment_collection(
            chunks=chunks,
            model=model,
            experiment_path=experiment_path,
            configuration=configuration,
        )

        print("Stored records:", collection.count())

        results = evaluate_configuration(
            questions=questions,
            model=model,
            collection=collection,
        )

        output["configurations"][name] = {
            "max_characters": configuration["max_chars"],
            "overlap_characters": configuration["overlap"],
            "max_tokens": MAX_TOKENS,
            "chunk_count": len(chunks),
            "collection_count": collection.count(),
            "results": results,
        }

        # Keep references alive while experiments run.
        _ = client

    output_path = (
        output_dir / "chunking_comparison_source_level.json"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== CHUNKING COMPARISON ==========")

    print(
        f"{'Configuration':<22}"
        f"{'Chunks':<10}"
        f"{'K':<6}"
        f"{'Hit Rate':<12}"
        f"{'Recall':<12}"
        f"{'Precision':<12}"
    )

    for name, configuration in output["configurations"].items():

        for k, result in configuration["results"].items():

            metrics = result["metrics"]

            print(
                f"{name:<22}"
                f"{configuration['chunk_count']:<10}"
                f"{k:<6}"
                f"{metrics['hit_rate']:<12.4f}"
                f"{metrics['recall']:<12.4f}"
                f"{metrics['precision']:<12.4f}"
            )

    print("\nResults saved to:", output_path)
    print("\nCHUNKING EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
