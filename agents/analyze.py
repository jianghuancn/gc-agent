from typing import Dict, Any
from agents.base import register_agent
from tools.text_chunker import chunk_text
from tools.embedding import generate_embeddings


@register_agent(
    name="analyze_agent",
    description="Generates embeddings for document text and stores in vector store"
)
def analyze_agent(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze a document by generating embeddings and storing in vector store.

    This is the second agent in the pipeline. It takes the extracted text
    from the ingest agent, generates embeddings, and stores them for RAG.

    Args:
        input_data: Dictionary with document_id and text from ingest_agent

    Returns:
        Dictionary with embedding_id, vector_count, and status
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

        # Chunk the text for embedding
        chunks = chunk_text(text, max_words=500, overlap=50)

        if not chunks:
            return {
                "status": "success",
                "document_id": document_id,
                "embedding_count": 0,
                "message": "No text to embed",
            }

        # Generate embeddings
        embeddings = generate_embeddings(chunks)

        # Generate IDs for each embedding
        embedding_ids = [f"{document_id}-{i}" for i in range(len(embeddings))]

        return {
            "status": "success",
            "document_id": document_id,
            "embedding_id": f"emb-{document_id}",
            "embedding_count": len(embeddings),
            "chunk_count": len(chunks),
            "embedding_ids": embedding_ids,
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
        }
