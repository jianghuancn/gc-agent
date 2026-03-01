import pytest
from agents.analyze import analyze_agent
from unittest.mock import patch


@patch("agents.analyze.generate_embeddings")
@patch("agents.analyze.chunk_text")
def test_analyze_agent_success(mock_text_chunker, mock_embedder):
    """Test analyze agent processes text successfully."""
    mock_text_chunker.return_value = ["chunk 1", "chunk 2"]
    mock_embedder.return_value = [[0.1, 0.2], [0.3, 0.4]]

    input_data = {
        "document_id": "test-doc-123",
        "text": "Sample document text",
    }

    result = analyze_agent(input_data)

    assert result["status"] == "success"
    assert result["document_id"] == "test-doc-123"
    assert result["embedding_count"] == 2
    mock_text_chunker.assert_called_once()
    mock_embedder.assert_called_once()


@patch("agents.analyze.chunk_text")
def test_analyze_agent_missing_text(mock_text_chunker):
    """Test analyze agent with missing text."""
    input_data = {
        "document_id": "test-doc-123",
    }

    result = analyze_agent(input_data)

    assert result["status"] == "error"
    assert "missing" in result["error"].lower()


@patch("agents.analyze.chunk_text")
def test_analyze_agent_empty_text(mock_text_chunker):
    """Test analyze agent with empty text."""
    mock_text_chunker.return_value = []

    input_data = {
        "document_id": "test-doc-123",
        "text": "Sample text",
    }

    result = analyze_agent(input_data)

    assert result["status"] == "success"
    assert result["embedding_count"] == 0
    assert result["message"] == "No text to embed"
