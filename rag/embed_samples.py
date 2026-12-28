
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# Representative passages derived from our curated corpus.
SAMPLES = [
    {
        "id": "P01",
        "source": "hdfs_architecture_3_5_0",
        "text": (
            "Each DataNode periodically sends heartbeat messages "
            "to the NameNode. If recent heartbeats are not received, "
            "the NameNode can mark the DataNode as dead. A network "
            "partition can also cause missing heartbeats."
        )
    },
    {
        "id": "P02",
        "source": "hdfs_architecture_3_5_0",
        "text": (
            "When a DataNode becomes unavailable, some HDFS blocks "
            "may have fewer replicas than their configured replication "
            "factor. The NameNode tracks blocks needing additional "
            "replicas and initiates re-replication."
        )
    },
    {
        "id": "P03",
        "source": "hdfs_user_guide_3_5_0",
        "text": (
            "During startup, the NameNode waits for DataNodes to report "
            "their blocks before leaving Safemode. Safemode is a "
            "read-only state in which filesystem modifications "
            "are not permitted."
        )
    },
    {
        "id": "P04",
        "source": "hdfs_user_guide_3_5_0",
        "text": (
            "HDFS fsck identifies filesystem inconsistencies, "
            "including missing blocks and under-replicated blocks. "
            "It is a diagnostic tool and does not automatically "
            "repair these problems."
        )
    },
    {
        "id": "P05",
        "source": "hdfs_commands_3_5_0",
        "text": (
            "The hdfs dfsadmin -report command provides cluster "
            "information about DataNodes. It can help investigate "
            "dead DataNodes and decommissioning states."
        )
    },
    {
        "id": "P06",
        "source": "hdfs_datanode_admin_3_5_0",
        "text": (
            "Decommissioning is an administrative process for "
            "removing a DataNode from the cluster. HDFS replicates "
            "its blocks elsewhere before decommissioning completes."
        )
    }
]


def main():
    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cuda"
    )

    print("Device:", model.device)
    print("Embedding dimensions:", model.get_embedding_dimension())

    texts = [sample["text"] for sample in SAMPLES]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=6
    )

    print("\n--- Embedding Results ---")

    print("Number of passages:", len(texts))
    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)

    print("\nIndividual vector shapes:")

    for sample, vector in zip(SAMPLES, embeddings):
        print(sample["id"], "->", vector.shape)

    # Check vector normalization.
    norms = np.linalg.norm(embeddings, axis=1)

    print("\nVector norms:")
    print(np.round(norms, 4))

    # Dot product of normalized vectors equals cosine similarity.
    similarity_matrix = embeddings @ embeddings.T

    print("\nCosine similarity matrix:")
    print(np.round(similarity_matrix, 3))

    # Cosine distance = 1 - cosine similarity.
    distance_matrix = 1 - similarity_matrix

    print("\nCosine distance matrix:")
    print(np.round(distance_matrix, 3))

    print("\nEmbedding generation successful.")


if __name__ == "__main__":
    main()
