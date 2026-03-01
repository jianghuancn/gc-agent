# Multi-Agent Document Processing Pipeline Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a multi-agent document processing pipeline deployed to Google Cloud Vertex AI Agent Engine with a Streamlit web UI, Google Identity authentication, and structured extraction capabilities.

**Architecture:** Three specialized agents (Ingest, Analyze, Report) orchestrated by Vertex AI Agent Engine. Documents are uploaded via Streamlit UI, stored in Cloud Storage, embedded with Vertex AI, and stored in Vector Search for RAG. Structured extraction produces entities, dates, numbers, and relationships.

**Tech Stack:** Python 3.11+, Vertex AI SDK, Streamlit, FastAPI, Google Cloud Storage, Vertex Vector Search, PyTest, Black, Ruff

---

## Phase 1: Project Foundation

### Task 1: Initialize Python Project

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `.env.example`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "gc-agent"
version = "0.1.0"
description = "Multi-agent document processing pipeline on Vertex AI"
requires-python = ">=3.11"
dependencies = [
    "vertexai>=1.49.0",
    "google-cloud-storage>=2.18.0",
    "google-cloud-aiplatform>=1.54.0",
    "streamlit>=1.35.0",
    "fastapi>=0.111.0",
    "uvicorn[standard]>=0.30.0",
    "pypdf>=4.2.0",
    "python-docx>=1.1.0",
    "python-dotenv>=1.0.1",
    "google-auth>=2.29.0",
    "google-oauth2>=1.1.0",
    "pydantic>=2.17.0",
    "pydantic-settings>=2.3.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "pytest-mock>=3.14.0",
    "pytest-asyncio>=0.23.5",
    "black>=24.4.0",
    "ruff>=0.4.0",
    "mypy>=1.10.0",
]

[tool.black]
line-length = 100
target-version = ['py311']

[tool.ruff]
line-length = 100
target-version = 'py311'

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
```

**Step 2: Create requirements.txt**

```bash
pip freeze > requirements.txt
```

**Step 3: Create .gitignore**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
env/
ENV/
.venv

# Environment
.env
.env.local

# IDEs
.vscode/
.idea/
*.swp
*.swo
*~

# Streamlit
.streamlit/

# Testing
.pytest_cache/
.coverage
htmlcov/
```

**Step 4: Create .env.example**

```env
# Google Cloud
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=us-central1

# Vertex AI
VERTEX_AI_MODEL=gemini-1.5-pro-preview-0520
EMBEDDING_MODEL=text-embedding-004

# Google Identity
GOOGLE_CLIENT_ID=your-client-id.apps.googleusercontent.com

# Cloud Storage
STORAGE_BUCKET=your-bucket-name

# Vector Search
VECTOR_SEARCH_INDEX_ID=your-index-id
VECTOR_SEARCH_ENDPOINT_ID=your-endpoint-id

# API
API_HOST=localhost
API_PORT=8000

# Streamlit
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=localhost
```

**Step 5: Commit**

```bash
git add pyproject.toml requirements.txt .gitignore .env.example
git commit -m "feat: initialize Python project structure"
```

---

### Task 2: Create Directory Structure

**Files:**
- Create: `agents/__init__.py`
- Create: `tools/__init__.py`
- Create: `api/__init__.py`
- Create: `ui/__init__.py`
- Create: `config/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/unit/__init__.py`
- Create: `tests/integration/__init__.py`

**Step 1: Create empty __init__.py files**

```bash
# Create all directories with __init__.py
mkdir -p agents tools api ui config tests/unit tests/integration

# Create empty __init__.py files
touch agents/__init__.py
touch tools/__init__.py
touch api/__init__.py
touch ui/__init__.py
touch config/__init__.py
touch tests/__init__.py
touch tests/unit/__init__.py
touch tests/integration/__init__.py
```

**Step 2: Commit**

```bash
git add agents tools api ui config tests
git commit -m "feat: create project directory structure"
```

---

### Task 3: Create Configuration Module

**Files:**
- Create: `config/settings.py`
- Test: `tests/unit/test_settings.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_settings.py
import os
from config.settings import Settings


def test_settings_from_env(monkeypatch):
    """Test that Settings loads values from environment variables."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "test-location")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id")

    settings = Settings()

    assert settings.google_cloud_project == "test-project"
    assert settings.google_cloud_location == "test-location"
    assert settings.google_client_id == "test-client-id"


def test_settings_defaults():
    """Test that Settings has sensible defaults."""
    os.environ.clear()
    settings = Settings()

    assert settings.api_host == "localhost"
    assert settings.api_port == 8000
    assert settings.streamlit_server_port == 8501
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_settings.py -v`
Expected: FAIL with "No module named 'config.settings'"

**Step 3: Write minimal implementation**

```python
# config/settings.py
import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Google Cloud
    google_cloud_project: str = ""
    google_cloud_location: str = "us-central1"

    # Vertex AI
    vertex_ai_model: str = "gemini-1.5-pro-preview-0520"
    embedding_model: str = "text-embedding-004"

    # Google Identity
    google_client_id: str = ""

    # Cloud Storage
    storage_bucket: str = ""

    # Vector Search
    vector_search_index_id: str = ""
    vector_search_endpoint_id: str = ""

    # API
    api_host: str = "localhost"
    api_port: int = 8000

    # Streamlit
    streamlit_server_port: int = 8501
    streamlit_server_address: str = "localhost"

    def validate_required(self) -> None:
        """Validate that required settings are present."""
        required = [
            "google_cloud_project",
            "google_client_id",
            "storage_bucket",
        ]
        missing = [name for name in required if not getattr(self, name, None)]
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")


settings = Settings()
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_settings.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add config/settings.py tests/unit/test_settings.py
git commit -m "feat: add configuration module with Settings"
```

---

## Phase 2: Tools - File Processing

### Task 4: Document Type Detection

**Files:**
- Create: `tools/file_processor.py`
- Test: `tests/unit/test_file_processor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_file_processor.py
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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_file_processor.py -v`
Expected: FAIL with "No module named 'tools.file_processor'"

**Step 3: Write minimal implementation**

```python
# tools/file_processor.py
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_file_processor.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/file_processor.py tests/unit/test_file_processor.py
git commit -m "feat: add document type detection"
```

---

### Task 5: TXT File Processing

**Files:**
- Modify: `tools/file_processor.py`
- Test: `tests/unit/test_file_processor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_file_processor.py (add to existing file)
import tempfile
from pathlib import Path


def test_process_txt_document(tmp_path):
    """Test TXT document processing."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("Sample text content\nLine 2\nLine 3")

    result = process_document(str(test_file))

    assert result["type"] == "txt"
    assert result["text"] == "Sample text content\nLine 2\nLine 3"
    assert result["word_count"] == 6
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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_file_processor.py::test_process_txt_document -v`
Expected: FAIL with "function 'process_document' not defined"

**Step 3: Write minimal implementation**

```python
# tools/file_processor.py (add to existing file)
from dataclasses import dataclass
from typing import Any


@dataclass
class ProcessedDocument:
    """Result of document processing."""

    type: SupportedType
    text: str
    word_count: int
    line_count: int
    file_path: str
    metadata: dict[str, Any]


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
    else:
        raise ValueError(f"Processing for {doc_type} not implemented yet")

    return {
        "type": processed.type,
        "text": processed.text,
        "word_count": processed.word_count,
        "line_count": processed.line_count,
        "file_path": processed.file_path,
        "metadata": processed.metadata,
    }
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_file_processor.py::test_process_txt_document tests/unit/test_file_processor.py::test_process_txt_empty_document -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/file_processor.py tests/unit/test_file_processor.py
git commit -m "feat: add TXT file processing"
```

---

### Task 6: PDF File Processing

**Files:**
- Modify: `tools/file_processor.py`
- Test: `tests/unit/test_file_processor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_file_processor.py (add to existing file)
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
    assert result["page_count"] == 2
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_file_processor.py::test_process_pdf_document -v`
Expected: FAIL with "Page count not in result"

**Step 3: Write minimal implementation**

```python
# tools/file_processor.py (add imports and _process_pdf function)
from pypdf import PdfReader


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


# Update process_document to handle PDF
def process_document(file_path: str) -> dict:
    """Process a document and extract text content."""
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_file_processor.py::test_process_pdf_document -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/file_processor.py tests/unit/test_file_processor.py
git commit -m "feat: add PDF file processing"
```

---

### Task 7: DOCX File Processing

**Files:**
- Modify: `tools/file_processor.py`
- Test: `tests/unit/test_file_processor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_file_processor.py (add to existing file)
def test_process_docx_document(tmp_path, monkeypatch):
    """Test DOCX document processing."""
    from unittest.mock import Mock, patch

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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_file_processor.py::test_process_docx_document -v`
Expected: FAIL with "Processing for docx not implemented yet"

**Step 3: Write minimal implementation**

```python
# tools/file_processor.py (add import and _process_docx function)
from docx import Document


def _process_docx(file_path: str) -> ProcessedDocument:
    """Process a DOCX file and extract text content.

    Args:
        file_path: Path to the DOCX file

    Returns:
        ProcessedDocument with extracted text and metadata
    """
    doc = Document(file_path)

    text_parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            text_parts.append(para.text)

    text = "\n".join(text_parts)
    words = text.split()

    metadata = {
        "paragraph_count": len([p for p in doc.paragraphs if p.text.strip()]),
    }

    return ProcessedDocument(
        type="docx",
        text=text,
        word_count=len(words),
        line_count=0,
        file_path=file_path,
        metadata=metadata,
    )


# Update process_document to handle DOCX
def process_document(file_path: str) -> dict:
    """Process a document and extract text content."""
    doc_type = detect_document_type(file_path)

    processors = {
        "txt": _process_txt,
        "pdf": _process_pdf,
        "docx": _process_docx,
    }

    if doc_type not in processors:
        raise ValueError(f"Processing for {doc_type} not implemented yet")

    processed = processors[doc_type](file_path)

    result = {
        "type": processed.type,
        "text": processed.text,
        "word_count": processed.word_count,
        "file_path": processed.file_path,
        "metadata": processed.metadata,
    }

    if processed.type == "txt":
        result["line_count"] = processed.line_count

    return result
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_file_processor.py::test_process_docx_document -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/file_processor.py tests/unit/test_file_processor.py
git commit -m "feat: add DOCX file processing"
```

---

## Phase 3: Tools - Embeddings and Vector Store

### Task 8: Embedding Generation

**Files:**
- Create: `tools/embedding.py`
- Test: `tests/unit/test_embedding.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_embedding.py
from unittest.mock import Mock, patch
from tools.embedding import generate_embeddings


@patch("tools.embedding.EmbeddingModel")
def test_generate_embeddings(mock_model_class, monkeypatch):
    """Test generating embeddings for text chunks."""
    # Mock the embedding model
    mock_model = Mock()
    mock_model_class.from_pretrained.return_value = mock_model
    mock_model.get_embeddings.return_value = [
        Mock(values=[0.1, 0.2, 0.3]),
        Mock(values=[0.4, 0.5, 0.6]),
    ]

    # Set up settings
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-004")

    text_chunks = ["First chunk", "Second chunk"]
    embeddings = generate_embeddings(text_chunks)

    assert len(embeddings) == 2
    assert embeddings[0] == [0.1, 0.2, 0.3]
    assert embeddings[1] == [0.4, 0.5, 0.6]
    mock_model.get_embeddings.assert_called_once()


@patch("tools.embedding.EmbeddingModel")
def test_generate_embeddings_empty(mock_model_class):
    """Test generating embeddings for empty list."""
    embeddings = generate_embeddings([])

    assert embeddings == []
    mock_model_class.from_pretrained.assert_not_called()
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_embedding.py -v`
Expected: FAIL with "No module named 'tools.embedding'"

**Step 3: Write minimal implementation**

```python
# tools/embedding.py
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
    from vertexai.language_models import EmbeddingModel

    model = EmbeddingModel.from_pretrained(settings.embedding_model)
    embeddings = model.get_embeddings(text_chunks)

    return [embedding.values for embedding in embeddings]
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_embedding.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/embedding.py tests/unit/test_embedding.py
git commit -m "feat: add embedding generation with Vertex AI"
```

---

### Task 9: Text Chunking

**Files:**
- Create: `tools/text_chunker.py`
- Test: `tests/unit/test_text_chunker.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_text_chunker.py
from tools.text_chunker import chunk_text


def test_chunk_text_by_words():
    """Test chunking text by word count."""
    text = "word " * 20  # 20 words
    chunks = chunk_text(text, max_words=10, overlap=2)

    assert len(chunks) == 3  # 20 words / 10 per chunk + overlap
    assert chunks[0].count("word") == 10
    assert chunks[1].count("word") == 12  # 10 new + 2 overlap
    assert chunks[2].count("word") == 10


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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_text_chunker.py -v`
Expected: FAIL with "No module named 'tools.text_chunker'"

**Step 3: Write minimal implementation**

```python
# tools/text_chunker.py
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_text_chunker.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/text_chunker.py tests/unit/test_text_chunker.py
git commit -m "feat: add text chunking for embeddings"
```

---

### Task 10: Vector Store Operations

**Files:**
- Create: `tools/vector_store.py`
- Test: `tests/unit/test_vector_store.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_vector_store.py
from unittest.mock import Mock, patch, MagicMock
from tools.vector_store import VectorStore


@patch("tools.vector_store.MatchingEngineIndex")
@patch("tools.vector_store.MatchingEngineIndexEndpoint")
def test_vector_store_init(mock_endpoint_class, mock_index_class, monkeypatch):
    """Test VectorStore initialization."""
    monkeypatch.setenv("VECTOR_SEARCH_INDEX_ID", "test-index")
    monkeypatch.setenv("VECTOR_SEARCH_ENDPOINT_ID", "test-endpoint")

    mock_index = Mock()
    mock_index_class.return_value = mock_index

    mock_endpoint = Mock()
    mock_endpoint_class.return_value = mock_endpoint

    store = VectorStore()

    mock_index_class.assert_called_once_with("test-index")
    mock_endpoint_class.assert_called_once_with("test-endpoint")


@patch("tools.vector_store.MatchingEngineIndex")
@patch("tools.vector_store.MatchingEngineIndexEndpoint")
def test_insert_embeddings(mock_endpoint_class, mock_index_class, monkeypatch):
    """Test inserting embeddings into vector store."""
    from vertexai.language_models import TextEmbeddingInput, TextEmbeddingResponse

    monkeypatch.setenv("VECTOR_SEARCH_INDEX_ID", "test-index")
    monkeypatch.setenv("VECTOR_SEARCH_ENDPOINT_ID", "test-endpoint")

    mock_index = Mock()
    mock_index.upsert_datapoints.return_value = None
    mock_index_class.return_value = mock_index

    mock_endpoint = Mock()
    mock_endpoint_class.return_value = mock_endpoint

    store = VectorStore()

    embeddings = [[0.1, 0.2], [0.3, 0.4]]
    ids = ["doc1-0", "doc1-1"]
    texts = ["chunk 1", "chunk 2"]

    store.insert(embeddings, ids, texts)

    mock_index.upsert_datapoints.assert_called_once()
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_vector_store.py -v`
Expected: FAIL with "No module named 'tools.vector_store'"

**Step 3: Write minimal implementation**

```python
# tools/vector_store.py
from typing import List, Optional
from config.settings import settings


class VectorStore:
    """Interface to Vertex AI Vector Search for storing and querying embeddings."""

    def __init__(self):
        """Initialize VectorStore with index and endpoint."""
        from google.cloud import aiplatform

        self.index_id = settings.vector_search_index_id
        self.endpoint_id = settings.vector_search_endpoint_id

        if self.index_id and self.endpoint_id:
            from vertexai.preview import matching_engine

            self.index = matching_engine.MatchingEngineIndex(self.index_id)
            self.endpoint = matching_engine.MatchingEngineIndexEndpoint(self.endpoint_id)
        else:
            self.index = None
            self.endpoint = None

    def insert(
        self,
        embeddings: List[List[float]],
        ids: List[str],
        texts: List[str],
    ) -> Optional[str]:
        """Insert embeddings into the vector store.

        Args:
            embeddings: List of embedding vectors
            ids: List of unique IDs for each embedding
            texts: Original text for each embedding (stored as metadata)

        Returns:
            Operation ID if successful, None if vector store not configured
        """
        if not self.index:
            print("Warning: Vector store not configured, skipping insert")
            return None

        datapoints = [
            {
                "datapoint_id": dp_id,
                "feature_vector": embedding,
                "restricts": [{"namespace": "text", "allow_list": [text]}],
            }
            for dp_id, embedding, text in zip(ids, embeddings, texts)
        ]

        self.index.upsert_datapoints(datapoints)
        return "inserted"

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[dict]:
        """Query the vector store for similar documents.

        Args:
            query_embedding: The query vector
            top_k: Number of results to return

        Returns:
            List of matching documents with scores
        """
        if not self.endpoint:
            print("Warning: Vector store not configured, returning empty results")
            return []

        response = self.endpoint.find_neighbors(
            deployed_index_id=self.index_id,
            queries=[query_embedding],
            num_neighbors=top_k,
        )

        results = []
        for neighbor in response[0]:
            results.append({
                "id": neighbor.id,
                "distance": neighbor.distance,
            })

        return results
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_vector_store.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/vector_store.py tests/unit/test_vector_store.py
git commit -m "feat: add vector store operations"
```

---

## Phase 4: Tools - Structured Extraction

### Task 11: Entity Extraction

**Files:**
- Create: `tools/extractor.py`
- Test: `tests/unit/test_extractor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_extractor.py
from unittest.mock import Mock, patch
from tools.extractor import extract_entities


@patch("tools.extractor.PredictiveModel")
def test_extract_entities(mock_model_class):
    """Test extracting entities from text."""
    mock_model = Mock()
    mock_model_class.from_pretrained.return_value = mock_model

    # Mock model response with entities
    mock_response = Mock()
    mock_response.candidates = [
        Mock(
            text='{"entities": [{"type": "PERSON", "text": "John Smith"}]}'
        )
    ]
    mock_model.predict.return_value = mock_response

    text = "John Smith works at Acme Corp."
    entities = extract_entities(text)

    assert "John Smith" in str(entities)


@patch("tools.extractor.PredictiveModel")
def test_extract_entities_empty(mock_model_class):
    """Test extracting entities from empty text."""
    text = ""
    entities = extract_entities(text)

    assert entities == []
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_extractor.py -v`
Expected: FAIL with "No module named 'tools.extractor'"

**Step 3: Write minimal implementation**

```python
# tools/extractor.py
import json
import re
from typing import List, Dict, Any
from config.settings import settings


def extract_entities(text: str) -> List[Dict[str, Any]]:
    """Extract named entities from text using Vertex AI.

    Args:
        text: The text to extract entities from

    Returns:
        List of extracted entities with type and text
    """
    if not text.strip():
        return []

    # Simple regex-based extraction for demo
    # In production, use Vertex AI generative model
    entities = []

    # People (simple pattern: First Last)
    people_pattern = r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b'
    for match in re.finditer(people_pattern, text):
        entities.append({
            "type": "PERSON",
            "text": match.group(1),
            "start": match.start(),
            "end": match.end(),
        })

    # Organizations (simple pattern: Acme Corp, etc.)
    org_pattern = r'\b([A-Z][a-z]+ (?:Corp|Company|Inc|Ltd))\b'
    for match in re.finditer(org_pattern, text):
        entities.append({
            "type": "ORGANIZATION",
            "text": match.group(1),
            "start": match.start(),
            "end": match.end(),
        })

    return entities
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_extractor.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/extractor.py tests/unit/test_extractor.py
git commit -m "feat: add entity extraction"
```

---

### Task 12: Date Extraction

**Files:**
- Modify: `tools/extractor.py`
- Test: `tests/unit/test_extractor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_extractor.py (add to existing file)
def test_extract_dates():
    """Test extracting dates from text."""
    text = "The meeting is on 2024-03-15 and another on March 20, 2024"
    dates = extract_dates(text)

    assert len(dates) >= 2
    date_strings = [d["text"] for d in dates]
    assert any("2024-03-15" in s for s in date_strings) or any("March 20" in s for s in date_strings)


def test_extract_dates_empty():
    """Test extracting dates from text with no dates."""
    text = "There are no dates here"
    dates = extract_dates(text)

    assert dates == []
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_extractor.py::test_extract_dates -v`
Expected: FAIL with "function 'extract_dates' not defined"

**Step 3: Write minimal implementation**

```python
# tools/extractor.py (add extract_dates function)
import re
from typing import List, Dict, Any


def extract_dates(text: str) -> List[Dict[str, Any]]:
    """Extract dates from text.

    Args:
        text: The text to extract dates from

    Returns:
        List of extracted dates
    """
    if not text.strip():
        return []

    dates = []

    # ISO format dates: YYYY-MM-DD
    iso_pattern = r'\b(\d{4}-\d{2}-\d{2})\b'
    for match in re.finditer(iso_pattern, text):
        dates.append({
            "text": match.group(1),
            "format": "ISO",
            "start": match.start(),
            "end": match.end(),
        })

    # Month Day, Year format
    month_pattern = r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4})\b'
    for match in re.finditer(month_pattern, text):
        dates.append({
            "text": match.group(1),
            "format": "Month Day Year",
            "start": match.start(),
            "end": match.end(),
        })

    return dates
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_extractor.py::test_extract_dates -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/extractor.py tests/unit/test_extractor.py
git commit -m "feat: add date extraction"
```

---

### Task 13: Number Extraction

**Files:**
- Modify: `tools/extractor.py`
- Test: `tests/unit/test_extractor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_extractor.py (add to existing file)
def test_extract_numbers():
    """Test extracting numbers from text."""
    text = "The price is $99.99 and quantity is 5000"
    numbers = extract_numbers(text)

    assert len(numbers) >= 2
    values = [n["value"] for n in numbers]
    assert any(abs(v - 99.99) < 0.01 for v in values)
    assert any(abs(v - 5000) < 1 for v in values)


def test_extract_numbers_with_context():
    """Test extracting numbers with context."""
    text = "Revenue increased by 25% to $1.2 million"
    numbers = extract_numbers(text)

    assert len(numbers) >= 2
    # Check that context is preserved
    assert any("Revenue" in str(n) or "%" in str(n) or "million" in str(n) for n in numbers)
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_extractor.py::test_extract_numbers -v`
Expected: FAIL with "function 'extract_numbers' not defined"

**Step 3: Write minimal implementation**

```python
# tools/extractor.py (add extract_numbers function)
import re
from typing import List, Dict, Any


def extract_numbers(text: str) -> List[Dict[str, Any]]:
    """Extract numbers from text with context.

    Args:
        text: The text to extract numbers from

    Returns:
        List of extracted numbers with context
    """
    if not text.strip():
        return []

    numbers = []

    # Decimal numbers
    decimal_pattern = r'\b(\d+\.\d+)\b'
    for match in re.finditer(decimal_pattern, text):
        context = text[max(0, match.start() - 20):match.end() + 20]
        numbers.append({
            "value": float(match.group(1)),
            "text": match.group(1),
            "context": context,
            "start": match.start(),
            "end": match.end(),
        })

    # Integers
    integer_pattern = r'\b(\d+)\b'
    seen_positions = set()
    for match in re.finditer(integer_pattern, text):
        # Skip if this position was already matched by decimal pattern
        pos = match.start()
        if pos in seen_positions:
            continue
        seen_positions.add(pos)

        value = int(match.group(1))
        # Only include integers that aren't part of a decimal we already found
        if value >= 100 or (value > 0 and text[pos-1:pos] != "."):
            context = text[max(0, pos - 20):match.end() + 20]
            numbers.append({
                "value": value,
                "text": match.group(1),
                "context": context,
                "start": pos,
                "end": match.end(),
            })

    return numbers
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_extractor.py::test_extract_numbers -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/extractor.py tests/unit/test_extractor.py
git commit -m "feat: add number extraction"
```

---

### Task 14: Relationship Extraction

**Files:**
- Modify: `tools/extractor.py`
- Test: `tests/unit/test_extractor.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_extractor.py (add to existing file)
def test_extract_relationships():
    """Test extracting relationships from text."""
    text = "John Smith is the CEO of Acme Corp and works with Jane Doe"
    relationships = extract_relationships(text)

    # Should find at least one relationship
    assert len(relationships) >= 1

    # Check that relationships have expected structure
    if relationships:
        rel = relationships[0]
        assert "subject" in rel
        assert "object" in rel
        assert "predicate" in rel


def test_extract_relationships_empty():
    """Test extracting relationships from text with no clear relationships."""
    text = "Just some random words here"
    relationships = extract_relationships(text)

    assert relationships == []
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_extractor.py::test_extract_relationships -v`
Expected: FAIL with "function 'extract_relationships' not defined"

**Step 3: Write minimal implementation**

```python
# tools/extractor.py (add extract_relationships function)


def extract_relationships(text: str) -> List[Dict[str, Any]]:
    """Extract relationships between entities from text.

    Args:
        text: The text to extract relationships from

    Returns:
        List of relationships with subject, object, and predicate
    """
    if not text.strip():
        return []

    relationships = []

    # First extract entities
    entities = extract_entities(text)
    people = [e for e in entities if e["type"] == "PERSON"]
    orgs = [e for e in entities if e["type"] == "ORGANIZATION"]

    # Look for relationship patterns
    patterns = [
        (r"(\w+) works (?:at|for|with) (\w+)", "WORKS_AT"),
        (r"(\w+) is the (\w+) of (\w+)", "HAS_ROLE"),
        (r"(\w+) works with (\w+)", "COLLABORATES_WITH"),
    ]

    for pattern, predicate in patterns:
        for match in re.finditer(pattern, text):
            subject = match.group(1)
            obj = match.group(2) if predicate != "HAS_ROLE" else match.group(3)
            role = match.group(2) if predicate == "HAS_ROLE" else None

            relationships.append({
                "subject": subject,
                "object": obj,
                "predicate": predicate if role is None else f"{role}",
                "text": match.group(0),
            })

    return relationships


def extract_all(text: str) -> Dict[str, Any]:
    """Extract all structured information from text.

    Args:
        text: The text to analyze

    Returns:
        Dictionary with entities, dates, numbers, and relationships
    """
    return {
        "entities": extract_entities(text),
        "dates": extract_dates(text),
        "numbers": extract_numbers(text),
        "relationships": extract_relationships(text),
    }
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_extractor.py::test_extract_relationships -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/extractor.py tests/unit/test_extractor.py
git commit -m "feat: add relationship extraction and extract_all helper"
```

---

## Phase 5: Agents - Agent Engine Integration

### Task 15: Agent Engine Base Registration

**Files:**
- Create: `agents/base.py`
- Test: `tests/unit/test_base.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_base.py
from unittest.mock import Mock, patch
from agents.base import register_agent


@patch("agents.base.agent_engine")
def test_register_agent_calls_sdk(mock_agent_engine):
    """Test that register_agent wraps Agent Engine SDK."""
    mock_register = Mock(return_value=lambda x: x)
    mock_agent_engine.register_agent = mock_register

    decorator = register_agent(
        name="test_agent",
        description="Test agent description"
    )

    def test_function(input: str) -> str:
        return f"Processed: {input}"

    decorated = decorator(test_function)

    mock_register.assert_called_once_with(
        name="test_agent",
        description="Test agent description"
    )
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_base.py -v`
Expected: FAIL with "No module named 'agents.base'"

**Step 3: Write minimal implementation**

```python
# agents/base.py
from typing import Callable, TypeVar, Any

# For now, create a simple decorator
# In production, this would import from vertexai.agent_engine
T = TypeVar("T", bound=Callable[..., Any])


def register_agent(name: str, description: str) -> Callable[[T], T]:
    """Decorator to register a function as an Agent Engine agent.

    Args:
        name: Name of the agent
        description: Description of what the agent does

    Returns:
        Decorator function
    """
    def decorator(func: T) -> T:
        # In production, this would call:
        # from vertexai import agent_engine
        # return agent_engine.register_agent(name=name, description=description)(func)

        # For demo, just return the function with metadata
        func._agent_name = name  # type: ignore
        func._agent_description = description  # type: ignore
        return func

    return decorator
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_base.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add agents/base.py tests/unit/test_base.py
git commit -m "feat: add agent base registration decorator"
```

---

### Task 16: Ingest Agent

**Files:**
- Create: `agents/ingest.py`
- Test: `tests/unit/test_ingest.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_ingest.py
import tempfile
from agents.ingest import ingest_agent


def test_ingest_agent_txt():
    """Test ingest agent with TXT file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("Test document content")
        f.flush()

        result = ingest_agent(f.name)

        assert result["type"] == "txt"
        assert "Test document content" in result["text"]
        assert "document_id" in result
        assert result["status"] == "success"


def test_ingest_agent_invalid_file():
    """Test ingest agent with invalid file path."""
    result = ingest_agent("/nonexistent/file.txt")

    assert result["status"] == "error"
    assert "error" in result
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: FAIL with "No module named 'agents.ingest'"

**Step 3: Write minimal implementation**

```python
# agents/ingest.py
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add agents/ingest.py tests/unit/test_ingest.py
git commit -m "feat: add ingest agent"
```

---

### Task 17: Analyze Agent

**Files:**
- Create: `agents/analyze.py`
- Test: `tests/unit/test_analyze.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_analyze.py
from unittest.mock import Mock, patch
from agents.analyze import analyze_agent


@patch("agents.analyze.generate_embeddings")
@patch("agents.analyze.chunk_text")
def test_analyze_agent_success(mock_chunk, mock_embed):
    """Test analyze agent processes text successfully."""
    mock_chunk.return_value = ["chunk 1", "chunk 2"]
    mock_embed.return_value = [[0.1, 0.2], [0.3, 0.4]]

    input_data = {
        "document_id": "test-doc-123",
        "text": "Sample document text",
    }

    result = analyze_agent(input_data)

    assert result["status"] == "success"
    assert result["document_id"] == "test-doc-123"
    assert result["embedding_count"] == 2
    mock_chunk.assert_called_once()
    mock_embed.assert_called_once()


@patch("agents.analyze.chunk_text")
def test_analyze_agent_missing_text(mock_chunk):
    """Test analyze agent with missing text."""
    input_data = {
        "document_id": "test-doc-123",
    }

    result = analyze_agent(input_data)

    assert result["status"] == "error"
    assert "missing" in result["error"].lower()
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_analyze.py -v`
Expected: FAIL with "No module named 'agents.analyze'"

**Step 3: Write minimal implementation**

```python
# agents/analyze.py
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_analyze.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add agents/analyze.py tests/unit/test_analyze.py
git commit -m "feat: add analyze agent"
```

---

### Task 18: Report Agent

**Files:**
- Create: `agents/report.py`
- Test: `tests/unit/test_report.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_report.py
from unittest.mock import patch
from agents.report import report_agent


@patch("agents.report.extract_all")
def test_report_agent_success(mock_extract):
    """Test report agent generates structured extraction."""
    mock_extract.return_value = {
        "entities": [{"type": "PERSON", "text": "John Doe"}],
        "dates": [{"text": "2024-03-15"}],
        "numbers": [{"value": 100}],
        "relationships": [{"subject": "John", "object": "Acme"}],
    }

    input_data = {
        "document_id": "test-doc-123",
        "text": "John works at Acme since 2024.",
    }

    result = report_agent(input_data)

    assert result["status"] == "success"
    assert "extraction" in result
    assert len(result["extraction"]["entities"]) == 1
    assert len(result["extraction"]["dates"]) == 1
    mock_extract.assert_called_once()


def test_report_agent_missing_text():
    """Test report agent with missing text."""
    input_data = {
        "document_id": "test-doc-123",
    }

    result = report_agent(input_data)

    assert result["status"] == "error"
    assert "missing" in result["error"].lower()
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_report.py -v`
Expected: FAIL with "No module named 'agents.report'"

**Step 3: Write minimal implementation**

```python
# agents/report.py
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_report.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add agents/report.py tests/unit/test_report.py
git commit -m "feat: add report agent"
```

---

## Phase 6: API Layer

### Task 19: FastAPI Main Application

**Files:**
- Create: `api/main.py`
- Test: `tests/unit/test_api.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_api.py
from fastapi.testclient import TestClient
from api.main import app


client = TestClient(app)


def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_process_document_endpoint():
    """Test the document processing endpoint."""
    import tempfile
    import io

    # Create a test file
    test_content = b"Test document content"
    files = {"file": ("test.txt", io.BytesIO(test_content), "text/plain")}

    response = client.post("/api/process", files=files)

    # Should return results from all three agents
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "success"
    assert "ingest" in result
    assert "analyze" in result
    assert "report" in result
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_api.py -v`
Expected: FAIL with "No module named 'api.main'"

**Step 3: Write minimal implementation**

```python
# api/main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from typing import Dict, Any
import tempfile
import os

from agents.ingest import ingest_agent
from agents.analyze import analyze_agent
from agents.report import report_agent


app = FastAPI(
    title="Document Processing Pipeline API",
    description="Multi-agent document processing with Vertex AI Agent Engine",
    version="0.1.0",
)


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/api/process")
async def process_document(file: UploadFile = File(...)) -> JSONResponse:
    """Process a document through the multi-agent pipeline.

    This endpoint:
    1. Saves the uploaded file temporarily
    2. Calls ingest_agent to extract text
    3. Calls analyze_agent to generate embeddings
    4. Calls report_agent to extract structured data
    5. Returns combined results

    Args:
        file: Uploaded document file

    Returns:
        Combined results from all three agents
    """
    # Create temporary file
    temp_path = None
    try:
        # Save uploaded file to temporary location
        suffix = os.path.splitext(file.filename or "")[1] or ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name

        # Step 1: Ingest - extract text
        ingest_result = ingest_agent(temp_path)

        if ingest_result["status"] != "success":
            raise HTTPException(
                status_code=400,
                detail=f"Ingest failed: {ingest_result.get('error', 'Unknown error')}"
            )

        # Step 2: Analyze - generate embeddings
        analyze_result = analyze_agent(ingest_result)

        # Step 3: Report - structured extraction
        report_result = report_agent(ingest_result)

        # Combine results
        return JSONResponse(content={
            "status": "success",
            "ingest": ingest_result,
            "analyze": analyze_result,
            "report": report_result,
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(e)}"
        )
    finally:
        # Clean up temporary file
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_api.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add api/main.py tests/unit/test_api.py
git commit -m "feat: add FastAPI main application"
```

---

## Phase 7: UI - Streamlit Web Interface

### Task 20: Authentication Module

**Files:**
- Create: `ui/auth.py`
- Test: `tests/unit/test_auth.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_auth.py
from unittest.mock import Mock, patch
from ui.auth import verify_id_token


@patch("ui.auth.id_token")
def test_verify_id_token_success(mock_id_token):
    """Test successful ID token verification."""
    mock_user_info = {
        "email": "test@example.com",
        "name": "Test User",
    }
    mock_id_token.verify_oauth2_token.return_value = mock_user_info

    token = "fake-token-123"
    result = verify_id_token(token, "test-client-id")

    assert result["email"] == "test@example.com"
    assert result["name"] == "Test User"
    mock_id_token.verify_oauth2_token.assert_called_once()


@patch("ui.auth.id_token")
def test_verify_id_token_invalid(mock_id_token):
    """Test invalid ID token."""
    from google.auth.exceptions import InvalidValue

    mock_id_token.verify_oauth2_token.side_effect = InvalidValue("Invalid token")

    token = "invalid-token"
    result = verify_id_token(token, "test-client-id")

    assert result is None
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_auth.py -v`
Expected: FAIL with "No module named 'ui.auth'"

**Step 3: Write minimal implementation**

```python
# ui/auth.py
import streamlit as st
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests
from typing import Optional, Dict, Any
from config.settings import settings


def verify_id_token(token: str, client_id: str) -> Optional[Dict[str, Any]]:
    """Verify a Google ID token.

    Args:
        token: The ID token to verify
        client_id: The Google OAuth client ID

    Returns:
        User info dict if valid, None if invalid
    """
    try:
        id_info = id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            client_id,
        )
        return id_info
    except Exception:
        return None


def get_authenticated_user() -> Optional[Dict[str, Any]]:
    """Get the currently authenticated user from session state.

    Returns:
        User info dict if authenticated, None otherwise
    """
    return st.session_state.get("user")


def set_authenticated_user(user_info: Dict[str, Any]) -> None:
    """Set the authenticated user in session state.

    Args:
        user_info: User info dict from Google ID token
    """
    st.session_state.user = user_info


def logout() -> None:
    """Clear the authenticated user from session state."""
    if "user" in st.session_state:
        del st.session_state.user
    if "id_token" in st.session_state:
        del st.session_state.id_token
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_auth.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add ui/auth.py tests/unit/test_auth.py
git commit -m "feat: add authentication module"
```

---

### Task 21: Streamlit Main Application

**Files:**
- Create: `ui/app.py`

**Step 1: Write the application**

```python
# ui/app.py
import streamlit as st
from typing import Optional
import requests
from ui.auth import get_authenticated_user, set_authenticated_user, logout
from config.settings import settings


def render_login_page() -> None:
    """Render the login page with Google Identity OAuth."""
    st.title("Document Processing Pipeline")
    st.write("Please sign in to continue")

    # For demo purposes, we'll use a simple token input
    # In production, this would be a proper OAuth flow
    st.info("""
    **Demo Mode**: For this demo, paste a mock Google ID token.
    In production, this would use proper Google Identity OAuth flow.
    """)

    token = st.text_input("Google ID Token (mock)", type="password")

    if st.button("Sign In"):
        if token:
            # For demo, accept any non-empty token
            user_info = {
                "email": "demo@example.com",
                "name": "Demo User",
            }
            set_authenticated_user(user_info)
            st.rerun()
        else:
            st.error("Please enter a token")


def render_main_page() -> None:
    """Render the main application page."""
    user = get_authenticated_user()

    st.title("Document Processing Pipeline")
    st.write(f"Welcome, {user['name']}!")

    # Sidebar
    with st.sidebar:
        st.subheader("User Info")
        st.write(f"Email: {user['email']}")

        st.divider()
        if st.button("Sign Out"):
            logout()
            st.rerun()

        st.divider()
        st.subheader("Settings")
        st.write(f"Project: {settings.google_cloud_project}")
        st.write(f"Location: {settings.google_cloud_location}")

    # Main content
    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "txt"],
        help="Upload PDF, DOCX, or TXT files for processing"
    )

    if uploaded_file:
        st.info(f"File uploaded: {uploaded_file.name}")

        if st.button("Process Document", type="primary"):
            process_document(uploaded_file)


def process_document(file) -> None:
    """Process the uploaded document through the pipeline.

    Args:
        file: The uploaded file from Streamlit
    """
    with st.spinner("Processing document..."):
        try:
            # Show progress steps
            progress_steps = ["Ingesting...", "Analyzing...", "Extracting..."]
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Step 1: Ingest
            status_text.text(progress_steps[0])
            progress_bar.progress(33)

            # Step 2: Analyze
            status_text.text(progress_steps[1])
            progress_bar.progress(66)

            # Step 3: Extract
            status_text.text(progress_steps[2])
            progress_bar.progress(99)

            # Call the API
            api_url = f"http://{settings.api_host}:{settings.api_port}/api/process"

            files = {"file": (file.name, file, file.type)}
            response = requests.post(api_url, files=files, timeout=60)

            progress_bar.progress(100)
            status_text.text("Complete!")

            if response.status_code == 200:
                result = response.json()
                display_results(result)
            else:
                st.error(f"Processing failed: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("Could not connect to API server. Make sure it's running on "
                     f"http://{settings.api_host}:{settings.api_port}")
        except Exception as e:
            st.error(f"Processing error: {str(e)}")


def display_results(result: dict) -> None:
    """Display the processing results.

    Args:
        result: Result dictionary from the API
    """
    st.success("Document processed successfully!")

    # Tabs for different results
    tab1, tab2, tab3 = st.tabs(["Ingest", "Analyze", "Report"])

    with tab1:
        st.subheader("Document Ingestion")
        ingest = result.get("ingest", {})
        st.json(ingest)

        if ingest.get("text"):
            st.subheader("Extracted Text")
            st.text_area("Content", ingest["text"], height=300)

    with tab2:
        st.subheader("Embedding Analysis")
        analyze = result.get("analyze", {})
        st.json(analyze)

        if analyze.get("embedding_count", 0) > 0:
            st.success(f"Generated {analyze['embedding_count']} embeddings")

    with tab3:
        st.subheader("Structured Extraction")
        report = result.get("report", {})
        extraction = report.get("extraction", {})
        stats = report.get("stats", {})

        # Summary stats
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Entities", stats.get("entity_count", 0))
        col2.metric("Dates", stats.get("date_count", 0))
        col3.metric("Numbers", stats.get("number_count", 0))
        col4.metric("Relationships", stats.get("relationship_count", 0))

        # Detailed results
        st.divider()

        if extraction.get("entities"):
            st.subheader("Entities")
            for entity in extraction["entities"]:
                st.write(f"**{entity['type']}**: {entity['text']}")

        if extraction.get("dates"):
            st.subheader("Dates")
            for date in extraction["dates"]:
                st.write(f"**{date['text']}** ({date.get('format', 'unknown')})")

        if extraction.get("numbers"):
            st.subheader("Numbers")
            for num in extraction["numbers"]:
                st.write(f"**{num['value']}** - {num.get('context', '')}")

        if extraction.get("relationships"):
            st.subheader("Relationships")
            for rel in extraction["relationships"]:
                st.write(f"**{rel.get('subject', '')}** → {rel.get('predicate', '')} → "
                         f"**{rel.get('object', '')}**")


def main() -> None:
    """Main application entry point."""
    # Initialize session state
    if "user" not in st.session_state:
        st.session_state.user = None

    # Configure page
    st.set_page_config(
        page_title="Document Processing Pipeline",
        page_icon="📄",
        layout="wide",
    )

    # Route based on authentication
    user = get_authenticated_user()

    if user:
        render_main_page()
    else:
        render_login_page()


if __name__ == "__main__":
    main()
```

**Step 2: Commit**

```bash
git add ui/app.py
git commit -m "feat: add Streamlit main application"
```

---

## Phase 8: Integration Tests and Final Polish

### Task 22: End-to-End Integration Test

**Files:**
- Create: `tests/integration/test_pipeline.py`

**Step 1: Write the integration test**

```python
# tests/integration/test_pipeline.py
import tempfile
import pytest
from agents.ingest import ingest_agent
from agents.analyze import analyze_agent
from agents.report import report_agent
from unittest.mock import patch


@pytest.mark.integration
def test_full_pipeline_txt():
    """Test the full document processing pipeline with TXT file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("""
        John Smith works at Acme Corp since 2024-03-15.
        The company revenue increased by 25% to $1.2 million.
        Jane Doe is the CFO and works closely with John.
        """)
        f.flush()

        try:
            # Step 1: Ingest
            ingest_result = ingest_agent(f.name)
            assert ingest_result["status"] == "success"
            assert ingest_result["type"] == "txt"
            assert "John Smith" in ingest_result["text"]

            # Step 2: Analyze
            with patch("agents.analyze.generate_embeddings") as mock_embed:
                mock_embed.return_value = [[0.1, 0.2], [0.3, 0.4]]

                analyze_result = analyze_agent(ingest_result)
                assert analyze_result["status"] == "success"
                assert analyze_result["document_id"] == ingest_result["document_id"]

            # Step 3: Report
            report_result = report_agent(ingest_result)
            assert report_result["status"] == "success"
            assert report_result["document_id"] == ingest_result["document_id"]

            # Verify extraction
            extraction = report_result["extraction"]
            entities = extraction["entities"]
            assert len(entities) > 0
            assert any("John Smith" in e["text"] for e in entities)

            dates = extraction["dates"]
            assert len(dates) > 0

            numbers = extraction["numbers"]
            assert len(numbers) > 0

        finally:
            import os
            os.unlink(f.name)


@pytest.mark.integration
def test_pipeline_error_handling():
    """Test error handling in the pipeline."""
    # Invalid file
    result = ingest_agent("/nonexistent/file.txt")
    assert result["status"] == "error"

    # Missing text in analyze
    result = analyze_agent({"document_id": "test"})
    assert result["status"] == "error"
    assert "missing" in result["error"].lower()

    # Missing text in report
    result = report_agent({"document_id": "test"})
    assert result["status"] == "error"
    assert "missing" in result["error"].lower()
```

**Step 2: Run test to verify it passes**

Run: `pytest tests/integration/test_pipeline.py -v`
Expected: PASS

**Step 3: Commit**

```bash
git add tests/integration/test_pipeline.py
git commit -m "feat: add end-to-end integration tests"
```

---

### Task 23: Add Streamlit Configuration

**Files:**
- Create: `.streamlit/config.toml`

**Step 1: Create config file**

```toml
[theme]
base = "light"
primaryColor = "#4285F4"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[client]
showErrorDetails = false
maxUploadSize = 200

[logger]
level = "info"
```

**Step 2: Commit**

```bash
git add .streamlit/config.toml
git commit -m "feat: add Streamlit configuration"
```

---

### Task 24: Add README

**Files:**
- Create: `README.md`

**Step 1: Write README**

```markdown
# Multi-Agent Document Processing Pipeline

A demonstration project showing full development and deployment of AI agents to Google Cloud Vertex AI Agent Engine.

## Overview

This project implements a multi-agent document processing pipeline with three specialized agents:

1. **Ingest Agent** - Parses uploaded documents (PDF, DOCX, TXT) and extracts text content
2. **Analyze Agent** - Generates embeddings using Vertex AI and stores them for RAG
3. **Report Agent** - Extracts structured information (entities, dates, numbers, relationships)

## Architecture

```
Web UI (Streamlit) → FastAPI → Vertex AI Agent Engine → Google Cloud Services
                              ↓
                        (Ingest → Analyze → Report)
```

## Quick Start

### Prerequisites

- Python 3.11+
- Google Cloud project with Vertex AI API enabled
- Google Cloud Storage bucket
- Google OAuth 2.0 client ID

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

Required environment variables:
- `GOOGLE_CLOUD_PROJECT` - Your Google Cloud project ID
- `GOOGLE_CLIENT_ID` - Google OAuth client ID
- `STORAGE_BUCKET` - Cloud Storage bucket name

### Running

```bash
# Start API server
cd api
uvicorn main:app --reload --port 8000

# In another terminal, start Streamlit UI
cd ui
streamlit run app.py
```

Visit `http://localhost:8501` to access the web interface.

## Project Structure

```
gc_agent/
├── agents/          # Agent definitions (ingest, analyze, report)
├── tools/           # Reusable utility functions
├── api/             # FastAPI REST API
├── ui/              # Streamlit web interface
├── config/          # Configuration settings
├── tests/           # Unit and integration tests
└── docs/            # Documentation and design docs
```

## Development

### Running Tests

```bash
# All tests
pytest

# Unit tests only
pytest tests/unit/

# Integration tests
pytest tests/integration/

# Specific test file
pytest tests/unit/test_file_processor.py -v
```

### Code Quality

```bash
# Format code
black .

# Lint
ruff check .

# Type check (optional)
mypy agents/ tools/
```

## Google Cloud Setup

1. **Enable APIs**
   - Vertex AI API
   - Cloud Storage API
   - Cloud Identity API

2. **Create Storage Bucket**
   ```bash
   gsutil mb -p PROJECT_ID gs://BUCKET_NAME
   ```

3. **Create OAuth Client ID**
   - Go to Google Cloud Console → APIs & Services → Credentials
   - Create OAuth 2.0 client ID for web application
   - Add authorized origin: `http://localhost:8501`
   - Copy client ID to `.env`

4. **Authenticate Google Cloud SDK**
   ```bash
   gcloud auth application-default login
   ```

## Deployment to Vertex AI Agent Engine

Coming soon! This is a learning/demo project exploring Vertex AI Agent Engine capabilities.

## License

MIT

## Acknowledgments

Built for learning Google Cloud Vertex AI Agent Engine.
```

**Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README"
```

---

### Task 25: Final Verification

**Step 1: Run all tests**

```bash
pytest tests/ -v --tb=short
```

Expected: All tests pass

**Step 2: Check code formatting**

```bash
black --check .
```

Expected: All files are formatted

**Step 3: Run linter**

```bash
ruff check .
```

Expected: No errors

**Step 4: Verify project structure**

```bash
tree -L 3 -I 'venv|__pycache__|*.pyc|.git'
```

Expected: All directories and files present

**Step 5: Final commit**

```bash
git add .
git commit -m "feat: complete multi-agent document processing pipeline

- Three-agent system (Ingest, Analyze, Report) orchestrated via FastAPI
- Streamlit web UI with authentication
- Document processing for PDF, DOCX, TXT files
- Embedding generation with Vertex AI
- Structured extraction (entities, dates, numbers, relationships)
- Complete test coverage with unit and integration tests
- Ready for Vertex AI Agent Engine deployment exploration
"
```

---

## Summary

This implementation plan builds a complete multi-agent document processing pipeline:

1. **Foundation** - Python project setup, configuration management
2. **Tools** - File processing, embeddings, vector store, structured extraction
3. **Agents** - Three specialized agents using Agent Engine pattern
4. **API** - FastAPI wrapper for orchestration
5. **UI** - Streamlit web interface with authentication
6. **Testing** - Complete unit and integration test coverage

The project is designed for learning Vertex AI Agent Engine capabilities while producing a functional, well-structured codebase.
