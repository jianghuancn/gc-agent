from pathlib import Path
from typing import Literal
from dataclasses import dataclass
from typing import Any
from pypdf import PdfReader


SupportedType = Literal["pdf", "docx", "txt", "json"]


@dataclass
class ProcessedDocument:
    """Result of document processing."""

    type: SupportedType
    text: str
    word_count: int
    line_count: int
    file_path: str
    metadata: dict[str, Any]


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


def _process_txt(file_path: str) -> ProcessedDocument:
    """Process a TXT file and extract text content.

    Args:
        file_path: Path to the TXT file

    Returns:
        ProcessedDocument with extracted text and metadata
    """
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    lines = text.splitlines()
    words = text.split()

    return ProcessedDocument(
        type="txt",
        text=text,
        word_count=len(words),
        line_count=max(1, len(lines)),
        file_path=file_path,
        metadata={},
    )


def _process_pdf(file_path: str) -> ProcessedDocument:
    """Process a PDF file and extract text content.

    Args:
        file_path: Path to the PDF file

    Returns:
        ProcessedDocument with extracted text and metadata
    """
    reader = PdfReader(file_path)
    pages = reader.pages

    text_parts = []
    for page in pages:
        text_parts.append(page.extract_text())

    text = "\n".join(text_parts)
    words = text.split()

    metadata = {
        "page_count": len(pages),
    }

    return ProcessedDocument(
        type="pdf",
        text=text,
        word_count=len(words),
        line_count=0,  # PDF line counting is unreliable
        file_path=file_path,
        metadata=metadata,
    )


def process_document(file_path: str) -> dict:
    """Process a document and extract text content.

    Args:
        file_path: Path to the document file

    Returns:
        Dictionary with extracted text and metadata
    """
    doc_type = detect_document_type(file_path)

    if doc_type == "txt":
        processed = _process_txt(file_path)
    elif doc_type == "pdf":
        processed = _process_pdf(file_path)
    else:
        raise ValueError(f"Processing for {doc_type} not implemented yet")

    result = {
        "type": processed.type,
        "text": processed.text,
        "word_count": processed.word_count,
        "file_path": processed.file_path,
        "metadata": processed.metadata,
    }

    # Add line_count for TXT only
    if processed.type == "txt":
        result["line_count"] = processed.line_count

    return result
