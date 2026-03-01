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
            client_id=client_id,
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


def render_login_page() -> None:
    """Render the login page with Google Identity OAuth."""
    st.title("Document Processing Pipeline")
    st.write("Please sign in to continue")

    st.info("""
    **Demo Mode**: For this demo, paste a mock Google ID token.
    In production, this would use proper Google Identity OAuth flow.

    You can create an OAuth 2.0 client ID at:
    https://console.cloud.google.com/apis/credentials
    """)

    token = st.text_input("Google ID Token (mock)", type="password")

    if st.button("Sign In"):
        if token:
            # In production, verify the token properly
            # user_info = verify_id_token(token, settings.google_client_id)
            # For demo, just use the token directly
            user_info = {"email": "demo@example.com", "name": "Demo User"}

            set_authenticated_user(user_info)
            st.rerun()


def render_user_info(user: Optional[Dict[str, Any]]) -> None:
    """Display user information."""
    st.sidebar.header("User Profile")
    if user:
        st.write(f"Email: {user.get('email')}")
        st.write(f"Name: {user.get('name')}")

        st.divider()
        if st.button("Sign Out"):
            logout()
            st.rerun()
