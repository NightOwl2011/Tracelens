
import json
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "tracelens_hdfs_troubleshooting"
EXPECTED_DIMENSIONS = 384

RAG_DIR = Path(__file__).resolve().parent
CHUNKS_FILE = RAG_DIR / "corpus" / "chunks" / "chunks.json"
DB_PATH = RAG_DIR / "vector_store" / "chroma"


def load_chunks():
    """Load and validate the generated chunk dataset."""

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {CHUNKS_FILE}"
        )

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    chunks = data["chunks"]

    if not chunks:
        raise ValueError("No chunks found.")

    ids = [chunk["id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    for chunk in chunks:
        if not chunk.get("text"):
            raise ValueError(f"Empty chunk: {chunk['id']}")

        metadata = chunk.get("metadata", {})

        required = [
            "source_id",
            "title",
            "section",
            "url",
            "attribution"
        ]

        for key in required:
            if not metadata.get(key):
                raise ValueError(
                    f"Missing metadata '{key}' in {chunk['id']}"
                )

    return chunks


def main():

    print("Loading chunks...")

    chunks = load_chunks()

    ids = [chunk["id"] for chunk in chunks]
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    print("Chunks loaded:", len(chunks))

    # Select GPU when available.
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\nLoading embedding model on:", device)

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=16
    )

    if embeddings.shape != (
        len(chunks),
        EXPECTED_DIMENSIONS
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    # Create local persistent ChromaDB storage.
    DB_PATH.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    # Disable Chroma's implicit embedding function.
    # We provide our Sentence Transformers embeddings directly.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": MODEL_NAME,
            "embedding_dimensions": EXPECTED_DIMENSIONS,
            "normalized_embeddings": True
        },
        embedding_function=None
    )

    # Remove outdated records if the corpus has changed.
    existing = collection.get(include=["metadatas"])

    current_ids = set(ids)

    stale_ids = [
        existing_id
        for existing_id in existing["ids"]
        if existing_id not in current_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)

    # Upsert makes repeated executions safe for existing IDs.
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    stored_count = collection.count()

    if stored_count != len(chunks):
        raise RuntimeError(
            f"Expected {len(chunks)} records, "
            f"found {stored_count}"
        )

    print("\n--- ChromaDB Results ---")
    print("Collection:", COLLECTION_NAME)
    print("Stored records:", stored_count)
    print("Embedding dimensions:", embeddings.shape[1])
    print("Distance metric: cosine")
    print("Device:", device)
    print("Database path:", DB_PATH)

    print("\nVector database creation successful.")


if __name__ == "__main__":
    main()
