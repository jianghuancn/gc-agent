from typing import List


def chunk_text(text: str, max_words: int = 500, overlap: int = 50) -> List[str]:
    """Split text into chunks for embedding generation.

    Args:
        text: The text to chunk
        max_words: Maximum words per chunk
        overlap: Number of words to overlap between chunks

    Returns:
        List of text chunks
    """
    if not text.strip():
        return []

    # Split into paragraphs
    paragraphs = text.split("\n\n")

    chunks = []
    current_chunk = []

    for para in paragraphs:
        para_words = para.split()

        # If adding this paragraph would exceed max_words, start new chunk
        if current_chunk and len(" ".join(current_chunk).split()) + len(para_words) > max_words:
            chunks.append(" ".join(current_chunk))

            # Start new chunk with overlap words
            overlap_words = " ".join(current_chunk[-overlap:]) if overlap > 0 else ""
            current_chunk = [overlap_words] if overlap_words else []

        current_chunk.extend(para_words)

    # Add final chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
