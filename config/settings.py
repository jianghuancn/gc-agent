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
