import pytest
from tools.file_processor import detect_document_type


@pytest.mark.parametrize("filename,expected_type", [
    ("document.pdf", "pdf"),
    ("document.docx", "docx"),
    ("document.txt", "txt"),
    ("document.DOCX", "docx"),  # case insensitive
    ("document.PDF", "pdf"),
    ("data.json", "json"),
])
def test_detect_document_type(filename, expected_type):
    """Test document type detection from filename."""
    result = detect_document_type(filename)
    assert result == expected_type


def test_detect_document_type_unsupported():
    """Test that unsupported types raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported document type"):
        detect_document_type("file.xyz")
