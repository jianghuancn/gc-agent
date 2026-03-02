from unittest.mock import Mock, patch, MagicMock
from ui.auth import verify_id_token


def test_verify_id_token_success():
    """Test successful token verification."""
    with patch("google.oauth2.id_token.verify_oauth2_token") as mock_verify:
        mock_verify.return_value = {
            "email": "test@example.com",
            "name": "Test User",
        }

        result = verify_id_token("fake-token", "test-client-id")

        assert result is not None
        assert result["email"] == "test@example.com"


def test_verify_id_token_invalid():
    """Test invalid token verification."""
    with patch("google.oauth2.id_token.verify_oauth2_token") as mock_verify:
        mock_verify.side_effect = Exception("Invalid token")

        result = verify_id_token("fake-token", "test-client-id")

        assert result is None


def test_verify_id_token_exception():
    """Test token verification with exception."""
    with patch("google.oauth2.id_token.verify_oauth2_token") as mock_verify:
        mock_verify.side_effect = Exception("Network error")

        result = verify_id_token("fake-token", "test-client-id")

        assert result is None
