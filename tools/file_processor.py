from pathlib import Path
from typing import Literal


SupportedType = Literal["pdf", "docx", "txt", "json"]


def detect_document_type(filename: str) -> SupportedType:
    """Detect document type from filename extension.

    Args:
        filename: Name of the file

    Returns:
        Document type: 'pdf', 'docx', 'txt', or 'json'

    Raises:
        ValueError: If the file type is not supported
    """
    ext = Path(filename).suffix.lower().lstrip(".")

    supported_types: list[SupportedType] = ["pdf", "docx", "txt", "json"]

    if ext not in supported_types:
        raise ValueError(f"Unsupported document type: {ext}")

    return ext
