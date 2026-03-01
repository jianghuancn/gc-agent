from unittest.mock import Mock, patch
from ui.auth import verify_id_token


@patch("ui.auth.id_token")
@patch("ui.auth.google_requests")
def test_verify_id_token_success(mock_verify, mock_requests):
    """Test successful token verification."""
    mock_verify.return_value = {
        "email": "test@example.com",
        "name": "Test User",
    }

    result = verify_id_token("fake-token", "test-client-id")

    assert result is not None
    assert result["email"] == "test@example.com"


@patch("ui.auth.id_token")
@patch("ui.auth.google_requests")
def test_verify_id_token_invalid(mock_verify, mock_requests):
    """Test invalid token verification."""
    mock_verify.side_effect = Exception("Invalid token")
    mock_requests.Request.return_value = Mock()

    result = verify_id_token("fake-token", "test-client-id")

    assert result is None


@patch("ui.auth.id_token")
@patch("ui.auth.google_requests")
def test_verify_id_token_exception(mock_verify, mock_requests):
    """Test token verification with exception."""
    mock_verify.side_effect = Exception("Network error")
    mock_requests.Request.return_value = Mock()

    result = verify_id_token("fake-token", "test-client-id")

    assert result is None
```
