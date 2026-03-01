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
