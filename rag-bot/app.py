import streamlit as st
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import finalize
from dotenv import load_dotenv
from grounding import STARTERS

load_dotenv()

# Set up page configurations
st.set_page_config(page_title="RAG Pipeline Bot", page_icon="🤖", layout="centered")

# Inject premium CSS for visual excellence
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Glowing title styling */
    .title-text {
        background: linear-gradient(135deg, #00C6FF 0%, #0072FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    /* Subtitle styling */
    .subtitle-text {
        color: #8A99AD;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Sidebar container styling */
    section[data-testid="stSidebar"] {
        background-color: #0E1117;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Glassmorphic card design for files/warnings */
    .doc-card {
        padding: 12px;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 8px;
        font-size: 0.95rem;
    }
    
    /* Suggested questions button styling */
    div.stButton > button {
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background-color: rgba(255, 255, 255, 0.05);
        color: #E2E8F0;
        font-size: 0.9rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        border-color: #0072FF;
        background-color: rgba(0, 114, 255, 0.1);
        color: #00C6FF;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Caching & Core Functions -----------------

class SessionIndex:
    """Release the private collection when Streamlit releases this session."""
    def __init__(self, db):
        self.db = db
        self.close = finalize(self, db.delete_collection)
        self.files = sorted({m["source"] for m in db.get(include=["metadatas"])["metadatas"]})
        self.answers = {}


def build_uploads(uploads):
    from index import build_vector_store

    skipped = []
    with TemporaryDirectory() as directory:
        for upload in uploads:
            name = Path(upload.name).name
            target = Path(directory) / name
            if not name or name.startswith(".") or target.exists():
                raise ValueError("Use distinct, visible filenames.")
            target.write_bytes(upload.getbuffer())
        db = build_vector_store(directory, session=True, skipped=skipped)
    return SessionIndex(db) if db is not None else None, skipped


state = st.session_state
state.setdefault("messages", [])
state.setdefault("uploader_key", 0)
current = state.get("current")
configured = bool(os.getenv("GEMINI_API_KEY", "").strip())

with st.sidebar:
    st.header("Documents")
    if current:
        for name in current.files:
            st.text(name)
    else:
        st.info("Upload files and build the index to start.")
    for name in state.get("skipped", []):
        st.warning(f"No readable text or extraction failed — {name}")
    uploads = st.file_uploader(
        "Select documents", accept_multiple_files=True,
        type=["txt", "pdf", "docx", "png", "jpg", "jpeg"],
        key=f"uploader_{state.uploader_key}",
    )
    st.caption("Each build replaces this session’s files and chat. Select all files to use together.")
    if st.button("Build Vector Index", disabled=not uploads, use_container_width=True):
        with st.spinner("Extracting text and building the index…"):
            try:
                new_index, skipped = build_uploads(uploads)
            except Exception:
                st.error("Indexing failed. Check filenames, file contents and model availability.")
            else:
                if new_index is None:
                    st.error("No readable text found. Check the files and OCR settings.")
                else:
                    state.current = new_index
                    state.skipped = skipped
                    state.messages = []
                    state.uploader_key += 1
                    st.rerun()
    if st.button("Clear Chat History", disabled=not state.messages, use_container_width=True):
        state.messages = []
        current.answers.clear()
        st.rerun()

st.markdown("<h1 class='title-text'>Document RAG Chatbot</h1>", unsafe_allow_html=True)
st.caption("Ask about your indexed files. Expand an answer to check its supporting text.")
if not configured:
    st.warning("Set GEMINI_API_KEY in Streamlit secrets or a local .env file to enable answers.")


def render(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Supporting passages"):
                for source in message["sources"]:
                    location = source["source"]
                    if "page" in source:
                        location += f" · Page {source['page']}"
                    st.text(location)
                    st.info(source["content"])


for message in state.messages:
    render(message)

ready = current is not None and configured
prompt = None
if ready and not state.messages:
    st.subheader("Explore your files")
    for column, (label, question) in zip(st.columns(len(STARTERS)), STARTERS.items()):
        if column.button(label, help=question, use_container_width=True):
            prompt = question
typed = st.chat_input("Ask about the indexed files", disabled=not ready)
if ready and (typed or prompt):
    from query import ask_question

    question = (typed or prompt).strip()
    if question:
        user = {"role": "user", "content": question}
        render(user)
        with st.spinner("Checking your files…"):
            if question in current.answers:
                answer, sources = current.answers[question]
            else:
                try:
                    answer, sources = ask_question(question, current.db)
                except Exception:
                    answer, sources = "Search failed. Rebuild the index and try again.", []
                if sources:
                    current.answers[question] = (answer, sources)
        state.messages.extend([user, {"role": "assistant", "content": answer, "sources": sources}])
        st.rerun()
