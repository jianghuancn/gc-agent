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
