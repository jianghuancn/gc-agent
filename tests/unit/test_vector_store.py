from unittest.mock import Mock, patch
from tools.vector_store import VectorStore


def test_vector_store_init_no_config(monkeypatch):
    """Test VectorStore initialization without config."""
    # Clear environment variables
    monkeypatch.delenv("VECTOR_SEARCH_INDEX_ID", raising=False)
    monkeypatch.delenv("VECTOR_SEARCH_ENDPOINT_ID", raising=False)

    store = VectorStore()

    assert store.index is None
    assert store.endpoint is None


def test_insert_no_vector_store(monkeypatch):
    """Test inserting when vector store is not configured."""
    monkeypatch.delenv("VECTOR_SEARCH_INDEX_ID", raising=False)
    monkeypatch.delenv("VECTOR_SEARCH_ENDPOINT_ID", raising=False)

    store = VectorStore()

    embeddings = [[0.1, 0.2], [0.3, 0.4]]
    ids = ["doc1-0", "doc1-1"]
    texts = ["chunk 1", "chunk 2"]

    result = store.insert(embeddings, ids, texts)

    # Should return None and not raise error
    assert result is None


def test_query_no_vector_store(monkeypatch):
    """Test querying when vector store is not configured."""
    monkeypatch.delenv("VECTOR_SEARCH_INDEX_ID", raising=False)
    monkeypatch.delenv("VECTOR_SEARCH_ENDPOINT_ID", raising=False)

    store = VectorStore()

    result = store.query([0.1, 0.2])

    # Should return empty list and not raise error
    assert result == []
