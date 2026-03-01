from typing import Dict, Any
from agents.base import register_agent
from tools.extractor import extract_all


@register_agent(
    name="report_agent",
    description="Extracts structured information (entities, dates, numbers, relationships) from document text"
)
def report_agent(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a structured report by extracting information from document text.

    This is the third and final agent in the pipeline. It takes the text
    from the ingest agent and produces structured extraction results.

    Args:
        input_data: Dictionary with document_id and text from ingest_agent

    Returns:
        Dictionary with extraction results and status
    """
    try:
        # Validate input
        if "text" not in input_data:
            return {
                "status": "error",
                "error": "Missing 'text' in input_data",
            }

        document_id = input_data.get("document_id", "unknown")
        text = input_data["text"]

        # Extract all structured information
        extraction = extract_all(text)

        # Generate summary stats
        stats = {
            "entity_count": len(extraction["entities"]),
            "date_count": len(extraction["dates"]),
            "number_count": len(extraction["numbers"]),
            "relationship_count": len(extraction["relationships"]),
        }

        return {
            "status": "success",
            "document_id": document_id,
            "extraction": extraction,
            "stats": stats,
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
        }
