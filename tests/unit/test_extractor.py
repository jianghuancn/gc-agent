from tools.extractor import extract_entities


def test_extract_entities():
    """Test extracting entities from text."""
    text = "John Smith works at Acme Corp since 2024-03-15."
    entities = extract_entities(text)

    assert len(entities) >= 2
    entity_types = [e["type"] for e in entities]
    assert "PERSON" in entity_types
    assert "ORGANIZATION" in entity_types


def test_extract_entities_empty():
    """Test extracting entities from empty text."""
    text = ""
    entities = extract_entities(text)

    assert entities == []
