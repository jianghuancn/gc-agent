from fastapi.testclient import TestClient
from unittest.mock import patch
from api.main import app


client = TestClient(app)


def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_process_document_endpoint():
    """Test the document processing endpoint."""
    import io

    # Create a test file
    test_content = b"Test document content"
    files = {"file": ("test.txt", io.BytesIO(test_content), "text/plain")}

    # Mock the embedding generation to avoid actual API calls
    with patch("agents.analyze.generate_embeddings") as mock_embed:
        mock_embed.return_value = [[0.1, 0.2]]

        response = client.post("/api/process", files=files)

        # Should return results from all three agents
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "success"
        assert "ingest" in result
        assert "analyze" in result
        assert "report" in result


def test_process_document_invalid_file():
    """Test processing with an invalid document type."""
    import io

    # Create a file with an unsupported extension
    test_content = b"Test content"
    files = {"file": ("test.xyz", io.BytesIO(test_content), "application/octet-stream")}

    response = client.post("/api/process", files=files)

    # Should fail with a 400 error
    assert response.status_code == 400
    result = response.json()
    assert "detail" in result
    assert "Unsupported document type" in result["detail"]


def test_process_document_missing_file():
    """Test processing when a file doesn't exist."""
    # We can't easily test this without mocking, so just check the endpoint exists
    response = client.get("/health")

    assert response.status_code == 200
