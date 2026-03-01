import json
import re
from typing import List, Dict, Any


def extract_entities(text: str) -> List[Dict[str, Any]]:
    """Extract named entities from text using Vertex AI.

    Args:
        text: The text to extract entities from

    Returns:
        List of extracted entities with type and text
    """
    if not text.strip():
        return []

    # Simple regex-based extraction for demo
    # In production, use Vertex AI generative model
    entities = []

    # People (simple pattern: First Last)
    people_pattern = r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b'
    for match in re.finditer(people_pattern, text):
        entities.append({
            "type": "PERSON",
            "text": match.group(1),
            "start": match.start(),
            "end": match.end(),
        })

    # Organizations (simple pattern: Acme Corp, etc.)
    org_pattern = r'\b([A-Z][a-z]+ (?:Corp|Company|Inc|Ltd))\b'
    for match in re.finditer(org_pattern, text):
        entities.append({
            "type": "ORGANIZATION",
            "text": match.group(1),
            "start": match.start(),
            "end": match.end(),
        })

    return entities


def extract_dates(text: str) -> List[Dict[str, Any]]:
    """Extract dates from text.

    Args:
        text: The text to extract dates from

    Returns:
        List of extracted dates
    """
    if not text.strip():
        return []

    dates = []

    # ISO format dates: YYYY-MM-DD
    iso_pattern = r'\b(\d{4}-\d{2}-\d{2})\b'
    for match in re.finditer(iso_pattern, text):
        dates.append({
            "text": match.group(1),
            "format": "ISO",
            "start": match.start(),
            "end": match.end(),
        })

    # Month Day, Year format
    month_pattern = r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4})\b'
    for match in re.finditer(month_pattern, text):
        dates.append({
            "text": match.group(1),
            "format": "Month Day Year",
            "start": match.start(),
            "end": match.end(),
        })

    return dates


def extract_numbers(text: str) -> List[Dict[str, Any]]:
    """Extract numbers from text with context.

    Args:
        text: The text to extract numbers from

    Returns:
        List of extracted numbers with context
    """
    if not text.strip():
        return []

    numbers = []

    # Decimal numbers
    decimal_pattern = r'\b(\d+\.\d+)\b'
    for match in re.finditer(decimal_pattern, text):
        context = text[max(0, match.start() - 20):match.end() + 20]
        numbers.append({
            "value": float(match.group(1)),
            "text": match.group(1),
            "context": context,
            "start": match.start(),
            "end": match.end(),
        })

    # Integers
    integer_pattern = r'\b(\d+)\b'
    seen_positions = set()
    for match in re.finditer(integer_pattern, text):
        # Skip if this position was already matched by decimal pattern
        pos = match.start()
        if pos in seen_positions:
            continue
        seen_positions.add(pos)

        value = int(match.group(1))
        # Only include integers that aren't part of a decimal we already found
        if value >= 100 or (value > 0 and text[pos-1:pos] != "."):
            context = text[max(0, pos - 20):match.end() + 20]
            numbers.append({
                "value": value,
                "text": match.group(1),
                "context": context,
                "start": pos,
                "end": match.end(),
            })

    return numbers


def extract_relationships(text: str) -> List[Dict[str, Any]]:
    """Extract relationships between entities from text.

    Args:
        text: The text to analyze

    Returns:
        List of relationships with subject, object, and predicate
    """
    if not text.strip():
        return []

    relationships = []

    # First extract entities
    entities = extract_entities(text)
    people = [e for e in entities if e["type"] == "PERSON"]
    orgs = [e for e in entities if e["type"] == "ORGANIZATION"]

    # Look for relationship patterns
    patterns = [
        (r"(\w+) works (?:at|for|with) (\w+)", "WORKS_AT"),
        (r"(\w+) is the (\w+) of (\w+)", "HAS_ROLE"),
        (r"(\w+) works with (\w+)", "COLLABORATES_WITH"),
    ]

    for pattern, predicate in patterns:
        for match in re.finditer(pattern, text):
            subject = match.group(1)
            obj = match.group(2) if predicate != "HAS_ROLE" else match.group(3)
            role = match.group(2) if predicate == "HAS_ROLE" else None

            relationships.append({
                "subject": subject,
                "object": obj,
                "predicate": predicate if role is None else f"{role}",
                "text": match.group(0),
            })

    return relationships


def extract_all(text: str) -> Dict[str, Any]:
    """Extract all structured information from text.

    Args:
        text: The text to analyze

    Returns:
        Dictionary with entities, dates, numbers, and relationships
    """
    return {
        "entities": extract_entities(text),
        "dates": extract_dates(text),
        "numbers": extract_numbers(text),
        "relationships": extract_relationships(text),
    }
