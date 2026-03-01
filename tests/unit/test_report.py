from agents.report import report_agent


def test_report_agent_success():
    """Test report agent generates structured extraction."""
    input_data = {
        "document_id": "test-doc-123",
        "text": "John Smith works at Acme Corp since 2024.",
    }

    result = report_agent(input_data)

    assert result["status"] == "success"
    assert result["document_id"] == "test-doc-123"
    assert "extraction" in result
    assert "stats" in result
    # Should extract at least 2 entities (John Smith and Acme Corp)
    assert len(result["extraction"]["entities"]) >= 2


def test_report_agent_missing_text():
    """Test report agent with missing text."""
    input_data = {
        "document_id": "test-doc-123",
    }

    result = report_agent(input_data)

    assert result["status"] == "error"
    assert "missing" in result["error"].lower()


def test_report_agent_stats():
    """Test report agent generates correct stats."""
    input_data = {
        "document_id": "test-doc-123",
        "text": "The value is 1000 and quantity is 5000.",
    }

    result = report_agent(input_data)

    assert result["status"] == "success"
    stats = result["stats"]
    assert stats["entity_count"] >= 0
    assert stats["number_count"] >= 2
    assert stats["date_count"] >= 0
