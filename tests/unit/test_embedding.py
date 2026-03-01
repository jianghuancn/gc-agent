from unittest.mock import Mock, patch
from tools.embedding import generate_embeddings


@patch("vertexai.language_models.TextEmbeddingModel")
def test_generate_embeddings(mock_model_class, monkeypatch):
    """Test generating embeddings for text chunks."""
    # Mock the embedding model
    mock_model = Mock()
    mock_model_class.from_pretrained.return_value = mock_model

    # Mock model response with embeddings
    mock_model.get_embeddings.return_value = [
        Mock(values=[0.1, 0.2, 0.3]),
        Mock(values=[0.4, 0.5, 0.6]),
    ]

    # Set up settings
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-004")

    text_chunks = ["First chunk", "Second chunk"]
    embeddings = generate_embeddings(text_chunks)

    assert len(embeddings) == 2
    assert embeddings[0] == [0.1, 0.2, 0.3]
    assert embeddings[1] == [0.4, 0.5, 0.6]
    mock_model.get_embeddings.assert_called_once()


@patch("vertexai.language_models.TextEmbeddingModel")
def test_generate_embeddings_empty(mock_model_class):
    """Test generating embeddings for empty list."""
    embeddings = generate_embeddings([])

    assert embeddings == []
    mock_model_class.from_pretrained.assert_not_called()
