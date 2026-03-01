from typing import List
from config.settings import settings


def generate_embeddings(text_chunks: List[str]) -> List[List[float]]:
    """Generate embeddings for text chunks using Vertex AI.

    Args:
        text_chunks: List of text strings to embed

    Returns:
        List of embedding vectors (each is a list of floats)
    """
    if not text_chunks:
        return []

    # Import here to allow mocking in tests
    from vertexai.language_models import TextEmbeddingModel

    model = TextEmbeddingModel.from_pretrained(settings.embedding_model)
    embeddings = model.get_embeddings(text_chunks)

    return [embedding.values for embedding in embeddings]
