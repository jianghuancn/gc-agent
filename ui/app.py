import requests
from typing import Dict, Any
import streamlit as st
from ui.auth import get_authenticated_user, set_authenticated_user, logout, render_login_page, render_user_info
from config.settings import settings

# Configure page - must be called at top level
st.set_page_config(
    page_title="Document Processing Pipeline",
    page_icon="📄",
    layout="wide",
)


def main() -> None:
    """Main application entry point."""
    # Initialize session state
    if "user" not in st.session_state:
        st.session_state.user = None

    # Route based on authentication
    user = get_authenticated_user()

    if user:
        render_main_page()
    else:
        render_login_page()


def render_main_page() -> None:
    """Render the main application page."""
    # Header
    st.title("Document Processing Pipeline")

    # Sidebar with user info
    with st.sidebar:
        st.subheader("User Profile")

        user = get_authenticated_user()
        if user:
            render_user_info(user)

        st.divider()

        st.subheader("System Status")
        st.write(f"Project: {settings.google_cloud_project}")
        st.write(f"Location: {settings.google_cloud_location}")
        st.write(f"Vertex AI Model: {settings.vertex_ai_model}")
        st.write(f"Vector Store: {'✓ Configured' if settings.vector_search_index_id else '✗ Not configured'}")

        st.divider()

    if st.button("Sign Out"):
        logout()
        st.rerun()

    # Main content
    st.header("Upload Document")

    # File upload section
    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "txt"],
        help="Upload PDF, DOCX, or TXT files for processing"
    )

    if uploaded_file:
        st.info(f"File uploaded: {uploaded_file.name}")
        st.info(f"Type: {uploaded_file.type}")
        st.info(f"Size: {uploaded_file.size} bytes")

        if st.button("Process Document", type="primary", use_container=True):
            process_document(uploaded_file)


def process_document(file) -> None:
    """Process a document through the multi-agent pipeline.

    Args:
        file: Uploaded file from Streamlit file_uploader
    """
    api_url = f"http://{settings.api_host}:{settings.api_port}/api/process"

    # Show progress steps
    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    with st.status("Processing..."):
        try:
            # Step 1: Ingest
            status_placeholder.text("Ingesting...")
            progress_placeholder.progress(0.33)

            # Prepare the file
            files = {"file": (file.name, file, file.type)}

            # Call the API
            response = requests.post(
                api_url,
                files=files,
                timeout=60,
            )

            if response.status_code == 200:
                result = response.json()

                # Step 2: Analyze
                status_placeholder.text("Analyzing...")
                progress_placeholder.progress(0.66)

                # Step 3: Report
                status_placeholder.text("Extracting...")
                progress_placeholder.progress(1.0)

                # Complete
                progress_placeholder.progress(1.0)
                status_placeholder.text("Complete!")

                display_results(result)
            else:
                st.error(f"Processing failed: {response.text}")
                st.error(f"Status code: {response.status_code}")

        except requests.exceptions.Timeout:
            st.error("Processing timed out. Please try with a smaller file or try again later.")
        except Exception as e:
            st.error(f"Processing error: {str(e)}")


def display_results(result: Dict[str, Any]) -> None:
    """Display the processing results."""
    st.success("Document processed successfully!")

    # Tabs for different results
    tab1, tab2, tab3 = st.tabs(["Ingest", "Analyze", "Report"])

    with tab1:
        st.subheader("Document Ingestion")
        st.json(result.get("ingest", {}))

    with tab2:
        st.subheader("Analysis")
        analyze = result.get("analyze", {})
        st.write(f"Generated {analyze.get('embedding_count', 0)} embeddings")

    with tab3:
        st.subheader("Structured Extraction")
        report = result.get("report", {})
        extraction = report.get("extraction", {})

        # Summary stats
        stats = report.get("stats", {})

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Entities", stats.get("entity_count", 0))
        col2.metric("Dates", stats.get("date_count", 0))
        col3.metric("Numbers", stats.get("number_count", 0))
        col4.metric("Relationships", stats.get("relationship_count", 0))

        # Detailed results
        if extraction.get("entities"):
            st.subheader("Entities")
            for entity in extraction["entities"][:10]:
                st.write(f"**{entity['type']}**: {entity['text']}")

        if extraction.get("dates"):
            st.subheader("Dates")
            for date in extraction["dates"][:10]:
                st.write(f"**{date['text']}** ({date.get('format', 'unknown')})")

        if extraction.get("numbers"):
            st.subheader("Numbers")
            for number in extraction["numbers"][:10]:
                context = number.get("context", "")[:50] if number.get("context") else ""
                st.write(f"**{number['value']}** - {context}")

        if extraction.get("relationships"):
            st.subheader("Relationships")
            for rel in extraction["relationships"][:10]:
                st.write(f"**{rel['subject']}** → {rel['predicate']}** → **{rel['object']}**")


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


def render_user_info(user) -> None:
    """Display user information."""
    st.sidebar.header("User Profile")
    if user:
        st.write(f"Email: {user.get('email')}")
        st.write(f"Name: {user.get('name')}")

    st.divider()

    if st.button("Sign Out"):
        logout()
        st.rerun()


if __name__ == "__main__":
    main()

