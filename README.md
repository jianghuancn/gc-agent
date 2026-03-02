# Document Processing Pipeline

A multi-agent document processing pipeline built on Vertex AI Agent Engine that ingests, analyzes, and reports on document content.

## Features

- **Multi-Agent Architecture**: Three specialized agents working in sequence
  - **Ingest Agent**: Extracts text from PDF, DOCX, and TXT files
  - **Analyze Agent**: Generates embeddings using Vertex AI Text Embedding API
  - **Report Agent**: Extracts structured information (entities, dates, numbers, relationships)

- **Web Interface**: Streamlit-based UI with Google Identity OAuth authentication
- **REST API**: FastAPI backend for programmatic access
- **Vector Search**: Stores embeddings in Vertex AI Vector Search for semantic search
- **Comprehensive Testing**: Full test suite with unit and integration tests

## Prerequisites

- Python 3.11+
- Google Cloud project with the following APIs enabled:
  - Vertex AI API
  - Cloud Storage API
  - Cloud Vector Search API
- Google OAuth 2.0 client ID (for authentication)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd gc_agent
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file with your configuration:
   ```env
   GOOGLE_CLOUD_PROJECT=your-project-id
   GOOGLE_CLOUD_LOCATION=us-central1
   VERTEX_AI_MODEL=textembedding-gecko@latest
   VECTOR_SEARCH_INDEX_ID=your-index-id
   GOOGLE_CLIENT_ID=your-oauth-client-id
   ```

## Usage

### Running the Web UI

```bash
streamlit run ui/app.py
```

The application will be available at `http://localhost:8501`

### Running the API Server

```bash
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`

### API Endpoints

- `GET /health` - Health check
- `POST /api/process` - Process a document through the pipeline

### API Example

```python
import requests

with open("document.pdf", "rb") as f:
    files = {"file": f}
    response = requests.post("http://localhost:8000/api/process", files=files)

result = response.json()
print(result["ingest"]["text"])
print(result["report"]["stats"])
```

## Running Tests

Run all tests:
```bash
pytest tests/
```

Run only unit tests:
```bash
pytest tests/unit/
```

Run only integration tests:
```bash
pytest tests/integration/
```

Run with coverage:
```bash
pytest tests/ --cov=.
```

## Project Structure

```
gc_agent/
├── agents/           # Agent implementations
│   ├── base.py       # Agent registration decorator
│   ├── ingest.py     # Document ingestion agent
│   ├── analyze.py    # Embedding generation agent
│   └── report.py     # Structured extraction agent
├── tools/            # Reusable tools
│   ├── file_processor.py  # Document parsing
│   ├── embedding.py       # Vertex AI embeddings
│   ├── text_chunker.py    # Text chunking
│   ├── vector_store.py    # Vector Search operations
│   └── extractor.py       # Information extraction
├── api/              # FastAPI backend
│   └── main.py
├── ui/               # Streamlit frontend
│   ├── app.py
│   └── auth.py       # OAuth authentication
├── config/           # Configuration
│   └── settings.py
├── tests/            # Test suite
│   ├── unit/
│   └── integration/
└── .streamlit/       # Streamlit configuration
```

## Architecture

The pipeline follows a three-stage workflow:

1. **Ingest Stage**: Parse document file and extract raw text
2. **Analyze Stage**: Chunk text and generate embeddings for semantic search
3. **Report Stage**: Extract structured information (entities, dates, numbers, relationships)

## Configuration

Configuration is managed through environment variables using `pydantic-settings`:

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_CLOUD_PROJECT` | Google Cloud project ID | - |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI region | `us-central1` |
| `VERTEX_AI_MODEL` | Text embedding model | `textembedding-gecko@latest` |
| `VECTOR_SEARCH_INDEX_ID` | Vector Search index ID | `None` |
| `GOOGLE_CLIENT_ID` | OAuth client ID | `None` |
| `API_HOST` | API server host | `localhost` |
| `API_PORT` | API server port | `8000` |

## Development

This project uses TDD (Test-Driven Development). When adding new features:

1. Write failing tests first
2. Implement the feature
3. Ensure tests pass
4. Run the full test suite

## License

MIT License

## Contributing

Contributions are welcome! Please submit pull requests or open issues for bugs and feature requests.
