from tools.extractor import extract_entities, extract_dates, extract_numbers, extract_relationships, extract_all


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


def test_extract_dates():
    """Test extracting dates from text."""
    text = "The meeting is on 2024-03-15 and another on March 20, 2024"
    dates = extract_dates(text)

    assert len(dates) >= 2
    date_strings = [d["text"] for d in dates]
    assert any("2024-03-15" in s for s in date_strings) or any("March 20" in s for s in date_strings)


def test_extract_dates_empty():
    """Test extracting dates from text with no dates."""
    text = "There are no dates here"
    dates = extract_dates(text)

    assert dates == []


def test_extract_numbers():
    """Test extracting numbers from text."""
    text = "The price is $99.99 and quantity is 5000"
    numbers = extract_numbers(text)

    assert len(numbers) >= 2
    values = [n["value"] for n in numbers]
    assert any(abs(v - 99.99) < 0.01 for v in values)
    assert any(abs(v - 5000) < 1 for v in values)


def test_extract_numbers_with_context():
    """Test extracting numbers with context."""
    text = "Revenue increased by 25% to $1.2 million"
    numbers = extract_numbers(text)

    assert len(numbers) >= 2
    # Check that context is preserved
    assert any("Revenue" in str(n) or "%" in str(n) or "million" in str(n) for n in numbers)


def test_extract_relationships():
    """Test extracting relationships from text."""
    text = "John Smith works at Acme Corp since 2024."
    relationships = extract_relationships(text)

    # Should find at least one relationship
    assert len(relationships) >= 1

    # Check that relationships have expected structure
    if relationships:
        rel = relationships[0]
        assert "subject" in rel
        assert "object" in rel
        assert "predicate" in rel


def test_extract_relationships_empty():
    """Test extracting relationships from text with no clear relationships."""
    text = "Just some random words here"
    relationships = extract_relationships(text)

    assert relationships == []


def test_extract_all():
    """Test extracting all information at once."""
    text = "John Smith works at Acme Corp since 2024-03-15 with a value of 1000."
    result = extract_all(text)

    assert "entities" in result
    assert "dates" in result
    assert "numbers" in result
    assert "relationships" in result
    assert len(result["dates"]) >= 1
    assert len(result["numbers"]) >= 1
