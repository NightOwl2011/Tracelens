
import json
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer
from collections.abc import Mapping, Sequence
from typing import Any

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "tracelens_hdfs_troubleshooting"

RAG_DIR = Path(__file__).resolve().parent

DB_PATH = RAG_DIR / "vector_store" / "chroma"

QUESTIONS_FILE = (
    RAG_DIR / "corpus" / "evaluation" / "questions.json"
)

TOP_K = 5
EMBEDDING_DIMENSIONS = 384
# Use a few questions covering different troubleshooting topics.
TEST_QUESTION_IDS = ["Q01", "Q03", "Q06", "Q07"]


def load_questions():
    """Load the existing troubleshooting evaluation questions."""

    with QUESTIONS_FILE.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    selected = [
        question
        for question in data["questions"]
        if question["question_id"] in TEST_QUESTION_IDS
    ]

    if len(selected) != len(TEST_QUESTION_IDS):
        raise ValueError("One or more test question IDs are missing.")

    return selected


def retrieve(query, model, collection, top_k=TOP_K):
    """Embed a query and retrieve its nearest knowledge passages."""

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be a positive integer.")

    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    collection_count = collection.count()

    if collection_count == 0:
        raise ValueError("The ChromaDB collection is empty.")

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    if query_embedding.shape != (384,):
        raise ValueError(
            f"Unexpected query embedding shape: {query_embedding.shape}"
        )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection_count),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    try:
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            "ChromaDB returned an invalid retrieval response."
        ) from exc

    result_lengths = {
        len(ids),
        len(documents),
        len(metadatas),
        len(distances),
    }

    if len(result_lengths) != 1:
        raise ValueError(
            "ChromaDB returned inconsistent retrieval results."
        )

    hits = []

    for i, chunk_id in enumerate(ids):

        distance = float(distances[i])

        hits.append({
            "chunk_id": chunk_id,
            "document": documents[i],
            "metadata": metadatas[i],
            "distance": distance,
            "similarity": 1.0 - distance,
        })

    return hits

def load_retrieval_resources():
    """
    Load the embedding model and connect to the existing
    local persistent ChromaDB collection.

    Returns:
        model, client, collection

    The caller keeps these resources alive for the
    duration of the report-generation run.
    """

    if not DB_PATH.is_dir():
        raise FileNotFoundError(
            f"ChromaDB storage directory not found: {DB_PATH}"
        )

    # Connect to the existing local database.
    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
    )

    if collection.count() == 0:
        raise ValueError(
            "The troubleshooting collection is empty."
        )

    # Verify the stored collection configuration.
    metadata = collection.metadata or {}

    stored_model = metadata.get("embedding_model")

    if stored_model and stored_model != MODEL_NAME:
        raise ValueError(
            f"Embedding model mismatch: {stored_model}"
        )

    stored_dimensions = metadata.get("embedding_dimensions")

    if (
        stored_dimensions is not None
        and stored_dimensions != EMBEDDING_DIMENSIONS
    ):
        raise ValueError(
            f"Embedding dimension mismatch: {stored_dimensions}"
        )

    distance_metric = metadata.get("hnsw:space")

    if distance_metric and distance_metric != "cosine":
        raise ValueError(
            f"Unexpected distance metric: {distance_metric}"
        )

    # Load the existing model only after validating storage.
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    return model, client, collection

def build_incident_query(
    incident: Mapping[str, Any],
    log_evidence: Sequence[Mapping[str, Any]],
) -> str:
    """
    Build a semantic-search query from an incident
    and its selected original HDFS log evidence.
    """

    required_fields = (
        "block_id",
        "statistical_prediction",
        "isolation_forest_prediction",
        "features",
    )

    missing_fields = [
        field
        for field in required_fields
        if field not in incident
    ]

    if missing_fields:
        raise ValueError(
            f"Incident is missing required fields: {missing_fields}"
        )

    features = incident["features"]

    if not isinstance(features, Mapping):
        raise TypeError(
            "Incident features must be a mapping."
        )

    query_parts = [
        "HDFS block anomaly investigation.",
        f"Block ID: {incident['block_id']}",
        (
            "Statistical baseline prediction: "
            f"{incident['statistical_prediction']}"
        ),
        (
            "Isolation Forest prediction: "
            f"{incident['isolation_forest_prediction']}"
        ),
    ]

    # Include an existing summary if one is supplied.
    summary = (
        incident.get("summary")
        or incident.get("anomaly_summary")
    )

    if isinstance(summary, str) and summary.strip():
        query_parts.append(
            f"Incident summary: {summary.strip()[:1000]}"
        )

    # Include the most meaningful block characteristics.
    feature_labels = (
        ("trace_length", "trace length"),
        ("unique_event_count", "unique event types"),
    )

    characteristics = []

    for feature_name, description in feature_labels:

        if feature_name in features:

            characteristics.append(
                f"{description}: {features[feature_name]}"
            )

    if characteristics:

        query_parts.append(
            "Observed block characteristics: "
            + "; ".join(characteristics)
        )

    # Include up to five original log messages.
    selected_logs = []

    for entry in log_evidence:

        if len(selected_logs) >= 5:
            break

        if not isinstance(entry, Mapping):
            continue

        message = entry.get("message")

        if not isinstance(message, str) or not message.strip():
            continue

        details = []

        if entry.get("line_number") is not None:
            details.append(f"line {entry['line_number']}")

        for field in ("level", "component"):

            value = entry.get(field)

            if value:
                details.append(str(value))

        prefix = " ".join(details)

        selected_logs.append(
            f"{prefix}: {message[:500]}"
            if prefix
            else message[:500]
        )

    if selected_logs:

        query_parts.append(
            "Selected original HDFS log evidence:\n"
            + "\n".join(selected_logs)
        )

    query_parts.append(
        "Find relevant Apache Hadoop HDFS troubleshooting "
        "guidance, possible explanations and diagnostic checks "
        "for these observed signals."
    )

    return "\n".join(query_parts)


def retrieve_for_incident(
    incident: Mapping[str, Any],
    log_evidence: Sequence[Mapping[str, Any]],
    model,
    collection,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """
    Retrieve troubleshooting documentation for one incident.

    Reuses the existing embedding model, ChromaDB collection
    and generic retrieve() function.
    """

    query = build_incident_query(
        incident=incident,
        log_evidence=log_evidence,
    )

    passages = retrieve(
        query=query,
        model=model,
        collection=collection,
        top_k=top_k,
    )

    return {
        "query": query,
        "passages": passages,
    }

def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading embedding model on:", device)

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    print("Connecting to persistent ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

    print("Collection:", collection.name)
    print("Stored records:", collection.count())

    if collection.count() == 0:
        raise ValueError("The ChromaDB collection is empty.")

    questions = load_questions()

    for question in questions:

        print("\n" + "=" * 75)
        print(question["question_id"])
        print(question["question"])
        print("=" * 75)

        hits = retrieve(
            query=question["question"],
            model=model,
            collection=collection,
            top_k=TOP_K
        )

        for rank, hit in enumerate(hits, start=1):

            metadata = hit["metadata"]

            print(f"\nRank: {rank}")
            print("Chunk ID:", hit["chunk_id"])
            print("Similarity:", round(hit["similarity"], 4))
            print("Cosine distance:", round(hit["distance"], 4))
            print("Source:", metadata["title"])
            print("Section:", metadata["section"])
            print("URL:", metadata["url"])
            print("Passage:", hit["document"][:350])


if __name__ == "__main__":
    main()
