import os
import pytest
import tempfile
from unittest.mock import Mock, patch
from agents.ingest import ingest_agent
from agents.analyze import analyze_agent
from agents.report import report_agent
from tools.text_chunker import chunk_text


@pytest.mark.integration
def test_full_pipeline_txt():
    """Test the full document processing pipeline with TXT file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("""
        John Smith works at Acme Corp since 2024-03-15.
        The company revenue increased by 25% to $1.2 million.
        Jane Doe is the CFO and works closely with John.
        """)
        f.flush()

    try:
        # Step 1: Ingest - extract text
        ingest_result = ingest_agent(f.name)

        assert ingest_result["status"] == "success"
        assert ingest_result["type"] == "txt"
        assert "John Smith" in ingest_result["text"]

        # Step 2: Analyze - generate embeddings
        with patch("agents.analyze.generate_embeddings") as mock_embed:
            mock_embed.return_value = [
                [0.1, 0.2],
                [0.3, 0.4],
            ]

            analyze_result = analyze_agent(ingest_result)

            assert analyze_result["status"] == "success"
            assert analyze_result["document_id"] == ingest_result["document_id"]
            # Check that embeddings were generated (depends on chunking)
            assert analyze_result["embedding_count"] > 0

            mock_embed.assert_called_once()

        # Step 3: Report - structured extraction
        with patch("agents.report.extract_all") as mock_extract:
            mock_extract.return_value = {
                "entities": [
                    {"type": "PERSON", "text": "John Smith"},
                    {"type": "PERSON", "text": "Jane Doe"},
                ],
                "dates": [
                    {"text": "2024-03-15"},
                ],
                "numbers": [
                    {"value": 1000, "text": "revenue increased by 25%"},
                    {"value": 1200000, "text": "The company revenue increased by 25% to $1.2 million"},
                ],
                "relationships": [
                    {"subject": "Smith", "object": "Acme Corp", "predicate": "WORKS_AT"},
                ],
            }

            report_result = report_agent(ingest_result)

            assert report_result["status"] == "success"
            assert report_result["document_id"] == ingest_result["document_id"]

            # Verify stats
            stats = report_result["stats"]
            assert stats["entity_count"] >= 2
            assert stats["date_count"] >= 1
            assert stats["number_count"] >= 2
            assert stats["relationship_count"] >= 1

    finally:
        # Cleanup
        if os.path.exists(f.name):
            try:
                os.unlink(f.name)
            except Exception:
                pass


@pytest.mark.integration
def test_pipeline_error_handling():
    """Test error handling in the pipeline."""
    # Test invalid file path
    result = ingest_agent("/nonexistent/file.txt")

    assert result["status"] == "error"
    assert "File not found" in result["error"]


@pytest.mark.integration
def test_pipeline_missing_text():
    """Test pipeline with empty document."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("")

    try:
        # Process with empty file
        result = ingest_agent(f.name)

        assert result["status"] == "success"

        # Empty text should have no meaningful entities
        analyze_result = analyze_agent(result)
        report_result = report_agent(result)

        assert analyze_result["status"] == "success"
        assert analyze_result["message"] == "No text to embed"

        # Report with empty content
        assert report_result["status"] == "success"
        stats = report_result["stats"]

        # Empty content should have minimal extraction
        assert stats["entity_count"] == 0
        assert stats["date_count"] == 0
        assert stats["number_count"] == 0
        assert stats["relationship_count"] == 0

    finally:
        # Cleanup
        os.unlink(f.name)


@pytest.mark.integration
def test_pipeline_with_mock_data():
    """Test pipeline with mocked data for analysis."""
    # Test data for report agent
    ingest_result = {
        "status": "success",
        "document_id": "test-doc-123",
        "type": "txt",
        "text": "Sample text for testing",
        "metadata": {},
        "file_path": "/tmp/test.txt",
    }

    with patch("agents.report.extract_all") as mock_extract:
        mock_extract.return_value = {
            "entities": [
                {"type": "PERSON", "text": "Sample text"},
            ],
            "dates": [],
            "numbers": [],
            "relationships": [],
        }

        report_result = report_agent(ingest_result)

        assert report_result["status"] == "success"
        assert report_result["document_id"] == "test-doc-123"
        assert report_result["stats"]["entity_count"] == 1


@pytest.mark.integration
def test_pipeline_empty_document():
    """Test pipeline with completely empty document."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("")

    try:
        # All three agents should handle empty content gracefully
        result = ingest_agent(f.name)

        assert result["status"] == "success"
        assert result["text"] == ""

        # Analyze empty text - should return "No text to embed"
        with patch("agents.analyze.chunk_text") as mock_chunker:
            mock_chunker.return_value = []

        analyze_result = analyze_agent(result)

        assert analyze_result["status"] == "success"
        assert analyze_result["message"] == "No text to embed"
        assert analyze_result["embedding_count"] == 0

        # Report empty content - should have no extractions
        with patch("agents.report.extract_all") as mock_extract:
            mock_extract.return_value = {
                "entities": [],
                "dates": [],
                "numbers": [],
                "relationships": [],
            }

            report_result = report_agent(result)

            assert report_result["status"] == "success"
            stats = report_result["stats"]

            assert stats["entity_count"] == 0
            assert stats["date_count"] == 0
            assert stats["number_count"] == 0
            assert stats["relationship_count"] == 0

    finally:
        if os.path.exists(f.name):
            os.unlink(f.name)
