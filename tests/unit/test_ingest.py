import tempfile
from agents.ingest import ingest_agent


def test_ingest_agent_txt():
    """Test ingest agent with TXT file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("Test document content")
        f.flush()

        result = ingest_agent(f.name)

        assert result["status"] == "success"
        assert result["type"] == "txt"
        assert "Test document content" in result["text"]
        assert "document_id" in result


def test_ingest_agent_invalid_file():
    """Test ingest agent with invalid file path."""
    result = ingest_agent("/nonexistent/file.txt")

    assert result["status"] == "error"
    assert "error" in result


def test_ingest_agent_missing_file():
    """Test ingest agent with file that doesn't exist."""
    result = ingest_agent("/tmp/nonexistent_file.txt")

    assert result["status"] == "error"
    assert "File not found" in result["error"]
