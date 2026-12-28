
import json
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "tracelens_hdfs_troubleshooting"

RAG_DIR = Path(__file__).resolve().parent

DB_PATH = RAG_DIR / "vector_store" / "chroma"

QUESTIONS_FILE = (
    RAG_DIR / "corpus" / "evaluation" / "questions.json"
)

TOP_K = 5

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

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if collection.count() == 0:
        raise ValueError("The ChromaDB collection is empty.")

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    if query_embedding.shape != (384,):
        raise ValueError(
            f"Unexpected query embedding shape: {query_embedding.shape}"
        )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    hits = []

    for i, chunk_id in enumerate(results["ids"][0]):

        distance = float(results["distances"][0][i])

        metadata = results["metadatas"][0][i]

        hits.append({
            "chunk_id": chunk_id,
            "document": results["documents"][0][i],
            "metadata": metadata,
            "distance": distance,
            "similarity": 1.0 - distance
        })

    return hits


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
