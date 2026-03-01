from tools.text_chunker import chunk_text


def test_chunk_text_by_words():
    """Test chunking text by word count."""
    text = "word " * 10 + "\n\n" + "word " * 10  # 20 words with paragraph break
    chunks = chunk_text(text, max_words=10, overlap=2)

    assert len(chunks) == 2  # 2 paragraphs, each fits in one chunk
    assert chunks[0].count("word") == 10
    assert chunks[1].count("word") == 12  # 2 overlap + 10 new


def test_chunk_text_short_text():
    """Test chunking text shorter than max_words."""
    text = "short text"
    chunks = chunk_text(text, max_words=100, overlap=5)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_empty():
    """Test chunking empty text."""
    chunks = chunk_text("", max_words=100, overlap=5)

    assert chunks == []


def test_chunk_text_preserves_structure():
    """Test that chunking respects paragraph boundaries when possible."""
    text = "Para one.\n\nPara two.\n\nPara three.\n\nPara four."
    chunks = chunk_text(text, max_words=10, overlap=0)

    # Check that paragraphs aren't split mid-sentence
    for chunk in chunks:
        assert not chunk.endswith(".\n\nPara")  # No mid-paragraph splits
