import pytest
import tempfile
from pathlib import Path
from tools.file_processor import detect_document_type, process_document
from unittest.mock import Mock, patch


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


def test_process_txt_document(tmp_path):
    """Test TXT document processing."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("Sample text content\nLine 2\nLine 3")

    result = process_document(str(test_file))

    assert result["type"] == "txt"
    assert result["text"] == "Sample text content\nLine 2\nLine 3"
    assert result["word_count"] == 7
    assert result["line_count"] == 3
    assert "file_path" in result


def test_process_txt_empty_document(tmp_path):
    """Test processing empty TXT document."""
    test_file = tmp_path / "empty.txt"
    test_file.write_text("")

    result = process_document(str(test_file))

    assert result["type"] == "txt"
    assert result["text"] == ""
    assert result["word_count"] == 0
    assert result["line_count"] == 1  # empty file has 1 line


def test_process_pdf_document(tmp_path, monkeypatch):
    """Test PDF document processing."""
    # Mock pypdf to avoid requiring a real PDF file
    from unittest.mock import Mock, patch

    mock_pdf = Mock()
    mock_pdf.pages = [
        Mock(extract_text=Mock(return_value="First page content")),
        Mock(extract_text=Mock(return_value="Second page content")),
    ]

    mock_reader = Mock(return_value=mock_pdf)
    monkeypatch.setattr("tools.file_processor.PdfReader", mock_reader)

    test_file = tmp_path / "test.pdf"
    test_file.write_text("fake pdf content")

    result = process_document(str(test_file))

    assert result["type"] == "pdf"
    assert result["text"] == "First page content\nSecond page content"
    assert result["word_count"] == 6
    assert result["metadata"]["page_count"] == 2


def test_process_docx_document(tmp_path, monkeypatch):
    """Test DOCX document processing."""
    # Mock python-docx
    mock_doc = Mock()
    mock_doc.paragraphs = [
        Mock(text="First paragraph"),
        Mock(text="Second paragraph"),
        Mock(text=""),
    ]
    mock_doc.tables = []

    monkeypatch.setattr("tools.file_processor.Document", Mock(return_value=mock_doc))

    test_file = tmp_path / "test.docx"
    test_file.write_text("fake docx content")

    result = process_document(str(test_file))

    assert result["type"] == "docx"
    assert "First paragraph" in result["text"]
    assert "Second paragraph" in result["text"]
    assert result["word_count"] == 4
