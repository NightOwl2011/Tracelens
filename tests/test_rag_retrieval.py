import rag.query_vector_store as query_module
import pytest
import rag.query_vector_store as query_module

def sample_incident():

    return {
        "incident_id": "incident-001",
        "run_id": "run-001",
        "block_id": "blk_123",

        "statistical_prediction": "Anomaly",
        "isolation_forest_prediction": "Anomaly",

        "features": {
            "trace_length": 12,
            "unique_event_count": 5,
        },
    }


def sample_logs():

    return [
        {
            "line_number": 105,
            "level": "ERROR",
            "component": "DataNode",
            "message": (
                "DataNode heartbeat response "
                "was not received."
            ),
        }
    ]


def test_build_incident_query():

    query = query_module.build_incident_query(
        incident=sample_incident(),
        log_evidence=sample_logs(),
    )

    assert "blk_123" in query
    assert "Statistical baseline prediction: Anomaly" in query
    assert "Isolation Forest prediction: Anomaly" in query

    assert "trace length: 12" in query
    assert "unique event types: 5" in query

    assert "DataNode heartbeat response" in query
    assert "Apache Hadoop HDFS troubleshooting" in query


def test_retrieve_for_incident_reuses_existing_retriever(
    monkeypatch,
):

    expected_passages = [
        {
            "chunk_id": "hdfs_chunk_001",
            "document": "DataNode heartbeat troubleshooting.",
            "metadata": {
                "title": "Apache Hadoop HDFS Architecture",
                "section": "DataNode Heartbeats",
            },
            "distance": 0.15,
            "similarity": 0.85,
        }
    ]

    captured = {}

    def fake_retrieve(
        query,
        model,
        collection,
        top_k,
    ):

        captured["query"] = query
        captured["top_k"] = top_k

        return expected_passages

    monkeypatch.setattr(
        query_module,
        "retrieve",
        fake_retrieve,
    )

    result = query_module.retrieve_for_incident(
        incident=sample_incident(),
        log_evidence=sample_logs(),
        model=object(),
        collection=object(),
        top_k=3,
    )

    assert result["query"] == captured["query"]

    assert result["passages"] == expected_passages

    assert captured["top_k"] == 3

    assert "DataNode heartbeat response" in result["query"]


def test_missing_incident_fields_are_rejected():

    incident = sample_incident()

    del incident["block_id"]

    try:

        query_module.build_incident_query(
            incident,
            sample_logs(),
        )

        assert False, "Expected ValueError"

    except ValueError as exc:

        assert "block_id" in str(exc)

def test_load_retrieval_resources_uses_local_collection(
    monkeypatch,
    tmp_path,
):

    captured = {}

    class FakeCollection:

        name = query_module.COLLECTION_NAME

        metadata = {
            "embedding_model": query_module.MODEL_NAME,
            "embedding_dimensions": 384,
            "hnsw:space": "cosine",
        }

        def count(self):
            return 21

    fake_collection = FakeCollection()

    class FakeClient:

        def get_collection(
            self,
            name,
            embedding_function=None,
        ):

            captured["collection_name"] = name
            captured["embedding_function"] = embedding_function

            return fake_collection

    fake_client = FakeClient()

    fake_model = object()

    monkeypatch.setattr(
        query_module,
        "DB_PATH",
        tmp_path,
    )

    def fake_client_factory(path):

        captured["database_path"] = path
        return fake_client

    def fake_model_factory(model_name, device):

        captured["model_name"] = model_name
        captured["device"] = device

        return fake_model

    monkeypatch.setattr(
        query_module.chromadb,
        "PersistentClient",
        fake_client_factory,
    )

    monkeypatch.setattr(
        query_module,
        "SentenceTransformer",
        fake_model_factory,
    )

    monkeypatch.setattr(
        query_module.torch.cuda,
        "is_available",
        lambda: True,
    )

    model, client, collection = (
        query_module.load_retrieval_resources()
    )

    assert model is fake_model
    assert client is fake_client
    assert collection is fake_collection

    assert captured["collection_name"] == (
        query_module.COLLECTION_NAME
    )

    assert captured["embedding_function"] is None

    assert captured["model_name"] == query_module.MODEL_NAME

    assert captured["device"] == "cuda"


def test_load_retrieval_resources_rejects_empty_collection(
    monkeypatch,
    tmp_path,
):

    class FakeCollection:

        metadata = {}

        def count(self):
            return 0

    class FakeClient:

        def get_collection(self, **kwargs):
            return FakeCollection()

    monkeypatch.setattr(
        query_module,
        "DB_PATH",
        tmp_path,
    )

    monkeypatch.setattr(
        query_module.chromadb,
        "PersistentClient",
        lambda **kwargs: FakeClient(),
    )

    def should_not_load_model(*args, **kwargs):
        pytest.fail(
            "Embedding model should not load for an empty collection."
        )

    monkeypatch.setattr(
        query_module,
        "SentenceTransformer",
        should_not_load_model,
    )

    with pytest.raises(ValueError, match="collection is empty"):

        query_module.load_retrieval_resources()
@pytest.mark.parametrize("query", [None, 123])
def test_retrieve_rejects_non_string_query(query):

    with pytest.raises(TypeError, match="Query must be a string"):

        query_module.retrieve(
            query=query,
            model=object(),
            collection=object(),
        )


@pytest.mark.parametrize("top_k", [0, -1])
def test_retrieve_rejects_non_positive_top_k(top_k):

    with pytest.raises(ValueError, match="positive integer"):

        query_module.retrieve(
            query="HDFS DataNode issue",
            model=object(),
            collection=object(),
            top_k=top_k,
        )


@pytest.mark.parametrize("top_k", [1.5, "5", True])
def test_retrieve_rejects_invalid_top_k_type(top_k):

    with pytest.raises(TypeError, match="positive integer"):

        query_module.retrieve(
            query="HDFS DataNode issue",
            model=object(),
            collection=object(),
            top_k=top_k,
        )


def test_retrieve_handles_no_matching_passages():

    class FakeEmbedding:

        shape = (384,)

        def tolist(self):
            return [0.0] * 384

    class FakeModel:

        def encode(self, *args, **kwargs):
            return [FakeEmbedding()]

    class FakeCollection:

        def count(self):
            return 10

        def query(self, **kwargs):
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

    result = query_module.retrieve(
        query="Unrelated troubleshooting query",
        model=FakeModel(),
        collection=FakeCollection(),
    )

    assert result == []