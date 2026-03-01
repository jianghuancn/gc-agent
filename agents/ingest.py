import os
import uuid
from typing import Dict, Any
from agents.base import register_agent
from tools.file_processor import process_document


@register_agent(
    name="ingest_agent",
    description="Parses uploaded documents and extracts text content"
)
def ingest_agent(file_path: str) -> Dict[str, Any]:
    """Ingest a document and extract its text content.

    This is the first agent in the pipeline. It handles document parsing
    and prepares the text for further processing.

    Args:
        file_path: Path to the document file

    Returns:
        Dictionary with document_id, extracted text, metadata, and status
    """
    try:
        # Check if file exists
        if not os.path.exists(file_path):
            return {
                "status": "error",
                "error": f"File not found: {file_path}",
            }

        # Process the document
        processed = process_document(file_path)

        # Generate a unique document ID
        document_id = str(uuid.uuid4())

        return {
            "status": "success",
            "document_id": document_id,
            "type": processed["type"],
            "text": processed["text"],
            "metadata": processed["metadata"],
            "file_path": file_path,
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
        }
