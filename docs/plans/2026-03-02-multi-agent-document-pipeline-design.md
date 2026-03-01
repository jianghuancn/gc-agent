# Multi-Agent Document Processing Pipeline - Design

**Date:** 2026-03-02
**Purpose:** Learning/demo project for Vertex AI Agent Engine
**Approach:** Vertex AI Agent Engine Native

## Overview

A multi-agent document processing pipeline deployed to Google Cloud Vertex AI Agent Engine. Users upload documents via a web UI, and the system processes them through three coordinated agents: Ingest (extract text), Analyze (embed and store for RAG), and Report (structured extraction).

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Web UI (Streamlit)                      │
│                    Google Identity OAuth                      │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              Vertex AI Agent Engine Orchestration             │
│                                                               │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────────────┐ │
│  │  Ingest  │───▶│ Analyze  │───▶│        Report            │ │
│  │  Agent   │    │  Agent   │    │        Agent             │ │
│  └──────────┘    └──────────┘    └──────────────────────────┘ │
└────────────────────┬────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
┌──────────────┐  ┌──────────┐  ┌──────────────┐
│  Cloud       │  │  Vertex  │  │  Cloud       │
│  Storage     │  │  Vector  │  │  Functions   │
│  (Documents) │  │  Search  │  │  (Extraction)│
└──────────────┘  └──────────┘  └──────────────┘
```

## Project Structure

```
gc_agent/
├── agents/
│   ├── __init__.py
│   ├── base.py              # Base agent/tool definitions
│   ├── ingest.py             # Document ingestion agent
│   ├── analyze.py            # Embedding and storage agent
│   └── report.py             # Extraction and reporting agent
├── tools/
│   ├── __init__.py
│   ├── file_processor.py     # PDF/DOCX/TXT parsing
│   ├── embedding.py          # Vertex AI text-embedding calls
│   ├── vector_store.py       # Vertex Vector Search operations
│   └── extractor.py          # Structured extraction logic
├── api/
│   ├── __init__.py
│   └── main.py               # FastAPI REST wrapper for Agent Engine
├── ui/
│   ├── __init__.py
│   ├── app.py                # Streamlit web UI
│   └── auth.py               # Google Identity OAuth handling
├── config/
│   ├── __init__.py
│   └── settings.py           # Environment variables and config
├── tests/
│   ├── unit/                 # Unit tests for individual components
│   └── integration/          # Integration tests with mock Vertex
├── pyproject.toml            # Python dependencies
├── requirements.txt          # Pinned versions for reproducibility
└── CLAUDE.md                 # This file
```

## Data Flow

1. **Upload** (User → UI → API)
   - User uploads file via Streamlit UI
   - UI sends file to FastAPI endpoint
   - File stored in Cloud Storage with unique ID

2. **Ingest Agent** (Agent Engine → Ingest Tool)
   - Agent Engine routes to Ingest Agent
   - `file_processor_tool` extracts text from document
   - Returns: `document_id`, `text_content`, `metadata`

3. **Analyze Agent** (Agent Engine → Embedding Tool)
   - Agent Engine passes extracted text to Analyze Agent
   - `embedding_tool` calls Vertex AI text-embedding API
   - `vector_store_tool` stores embeddings in Vertex Vector Search
   - Returns: `embedding_id`, `vector_count`

4. **Report Agent** (Agent Engine → Extraction Tool)
   - Agent Engine passes text to Report Agent
   - `extractor_tool` uses Vertex AI model for structured extraction
   - Returns JSON: `{entities: [], dates: [], numbers: [], relationships: []}`

5. **Result Display** (API → UI)
   - FastAPI returns combined results to UI
   - Streamlit displays extracted data and confirms storage

## Vertex AI Agent Engine Integration

**Agent Registration Pattern:**

Each agent is registered with Agent Engine using the Python SDK. The `register_agent` decorator in `agents/base.py` wraps Agent Engine's registration.

```python
from vertexai import agent_engine

def register_agent(name: str, description: str):
    def decorator(func):
        return agent_engine.register_agent(
            name=name,
            description=description
        )(func)
    return decorator
```

Agents are implemented as simple functions that call tools. Agent Engine handles routing between agents based on tool outputs.

## Web UI (Streamlit)

The Streamlit app provides:
- Google Identity OAuth authentication
- File upload with type validation (PDF, DOCX, TXT)
- Progress display showing which agent is running
- Results display in tables/cards

Authentication uses Google OAuth 2.0 client ID, with tokens stored in `st.session_state`.

## Authentication

Google Identity OAuth flow:
1. User clicks "Sign in with Google"
2. OAuth flow returns ID token
3. Token stored in session state
4. Token verified using `google.oauth2.id_token.verify_oauth2_token`

**Setup required:**
- OAuth 2.0 client ID in Google Cloud Console
- Authorized origins: `http://localhost:8501` (dev), production domain
- `GOOGLE_CLIENT_ID` environment variable

## Testing

**Unit Tests:**
- Test individual tools in isolation
- Mock external dependencies (Vertex AI, Cloud Storage)
- Use pytest framework

**Integration Tests:**
- Test agent-to-agent handoffs with mocked tools
- Mock Vertex AI SDK responses
- Verify end-to-end pipeline without real API calls

**No real API calls in test suite** - to avoid costs and ensure reliability.

## Development Commands

```bash
# Environment setup
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Local development - Web UI
cd ui && streamlit run app.py

# Local development - API server
cd api && uvicorn main:app --reload --port 8000

# Run tests
pytest                           # All tests
pytest tests/unit/              # Unit tests only
pytest tests/unit/test_file_processor.py -v  # Specific file
pytest -k "test_process_txt"    # Run tests matching name

# Format code
black .
ruff check .
ruff check --fix .

# Type checking (optional)
mypy agents/ tools/
```

## Key Dependencies

- `vertexai` - Vertex AI SDK for Agent Engine and Vector Search
- `streamlit` - Web UI
- `fastapi` + `uvicorn` - API layer
- `google-cloud-storage` - Document storage
- `pypdf` / `python-docx` - Document parsing
- `pytest` - Testing framework

## Outputs

The pipeline generates structured extraction from documents:
- **Entities**: People, organizations, locations
- **Dates**: Date/time references
- **Numbers**: Numerical values with context
- **Relationships**: Connections between entities

Documents are stored with embeddings in Vertex Vector Search for future RAG queries.

## Next Steps

This design document is approved. The next phase is to create a detailed implementation plan using the writing-plans skill.
