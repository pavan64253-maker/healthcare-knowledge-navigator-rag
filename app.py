"""Streamlit frontend for the Healthcare Knowledge Navigator RAG Assistant."""

from pathlib import Path
import html
from typing import Dict, List, Optional, Tuple

import streamlit as st

from modules.answer_generator import (
    DEFAULT_MODEL_NAME,
    MEDICAL_DISCLAIMER,
    AnswerGenerationError,
    check_ollama_status,
    generate_answer,
)
from modules.embeddings import (
    EMBEDDING_MODEL_NAME,
    EmbeddingError,
    generate_chunk_embeddings,
    load_embedding_model,
)
from modules.retriever import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    RetrievalError,
    build_contextual_query,
    retrieve_relevant_chunks,
)
from modules.text_processing import (
    DocumentProcessingError,
    load_and_process_documents,
)
from modules.vector_store import (
    VectorStoreError,
    create_faiss_index,
    get_index_vector_count,
)

DATA_DIR = Path("data")

EXAMPLE_QUESTIONS = [
    "What is diabetes?",
    "What is the role of insulin?",
    "What is hypertension?",
    "What are common risk factors for high blood pressure?",
    "What is a balanced diet?",
    "Why is physical activity important?",
    "What are common respiratory health concerns?",
    "What are healthy habits for heart health?",
]


@st.cache_resource(show_spinner=False)
def get_cached_embedding_model():
    """Load and cache the SentenceTransformer model once across Streamlit reruns."""
    return load_embedding_model(EMBEDDING_MODEL_NAME)


def _compute_data_fingerprint(data_dir: Path) -> Tuple[Tuple[str, int, int], ...]:
    """Build a lightweight fingerprint of .txt files to skip redundant re-embedding."""
    if not data_dir.exists() or not data_dir.is_dir():
        return tuple()
    return tuple(
        (path.name, path.stat().st_mtime_ns, path.stat().st_size)
        for path in sorted(data_dir.glob("*.txt"))
    )


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults = {
        "kb_ready": False,
        "kb_fingerprint": None,
        "chunks": [],
        "total_documents": 0,
        "total_chunks": 0,
        "total_vectors": 0,
        "faiss_index": None,
        "kb_warnings": [],
        "kb_status_message": "",
        "kb_error_message": "",
        "chat_history": [],
        "similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
        "pending_question": None,
        "ollama_status": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _inject_custom_css() -> None:
    """Apply a clean, modern white and light-blue healthcare theme."""
    st.markdown(
        """
        <style>
        /* App background and typography */
        .stApp {
            background-color: #F6FAFE;
            color: #1E293B;
            font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
        }

        .block-container {
            max-width: 1080px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #DCE8F5;
        }

        /* Hero card */
        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #EBF4FF 100%);
            border: 1px solid #CFE3FA;
            border-radius: 16px;
            padding: 1.75rem 2rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 16px rgba(15, 76, 129, 0.06);
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background-color: #DCEEFF;
            color: #0F4C81;
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }

        .hero-title {
            color: #0B3A63;
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }

        .hero-subtitle {
            color: #1A6FB5;
            font-size: 1.1rem;
            font-weight: 600;
            margin: 0 0 0.55rem 0;
        }

        .hero-desc {
            color: #475569;
            font-size: 0.97rem;
            margin: 0;
            line-height: 1.55;
        }

        /* Safety disclaimer banner */
        .disclaimer-banner {
            background-color: #EFF7FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #1A6FB5;
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 1.25rem;
            color: #1E3A5F;
            font-size: 0.9rem;
            line-height: 1.45;
        }

        /* Section cards */
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #DCE8F5;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(15, 76, 129, 0.04);
        }

        .section-heading {
            color: #0F4C81;
            font-size: 1.15rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }

        .section-sub {
            color: #64748B;
            font-size: 0.88rem;
            margin: 0 0 0.75rem 0;
        }

        /* Metric tiles */
        .metric-tile {
            background-color: #F8FBFF;
            border: 1px solid #DCE8F5;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            text-align: left;
            box-shadow: 0 1px 4px rgba(15, 76, 129, 0.03);
        }

        .metric-label {
            color: #64748B;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }

        .metric-value {
            color: #0B3A63;
            font-size: 1.35rem;
            font-weight: 700;
            line-height: 1.2;
        }

        .status-pill-ready {
            display: inline-block;
            background-color: #DCFCE7;
            color: #166534;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }

        .status-pill-pending {
            display: inline-block;
            background-color: #FEF3C7;
            color: #92400E;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }

        /* Source reference card */
        .source-card {
            background-color: #F8FBFF;
            border: 1px solid #D6E6F7;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }

        .source-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }

        .source-title {
            color: #0F4C81;
            font-weight: 600;
            font-size: 0.92rem;
        }

        .score-badge {
            background-color: #E0F0FF;
            color: #0B4A82;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
        }

        .source-meta {
            font-size: 0.82rem;
            color: #475569;
            margin-bottom: 0.45rem;
        }

        .source-passage {
            font-size: 0.88rem;
            color: #334155;
            background-color: #FFFFFF;
            border-left: 3px solid #93C5FD;
            padding: 0.55rem 0.75rem;
            border-radius: 4px;
            line-height: 1.5;
        }

        /* Primary button polish */
        div.stButton > button[kind="primary"] {
            background-color: #0F4C81;
            border-color: #0F4C81;
            border-radius: 10px;
            font-weight: 600;
        }

        div.stButton > button[kind="primary"]:hover {
            background-color: #1A6FB5;
            border-color: #1A6FB5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_and_disclaimer() -> None:
    """Display the healthcare hero section and educational disclaimer."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">
                <span>&#9877;</span>
                <span>Local Educational RAG Assistant &bull; Ollama + FAISS</span>
            </div>
            <h1 class="hero-title">Healthcare Knowledge Navigator</h1>
            <p class="hero-subtitle">Your AI-powered healthcare knowledge assistant.</p>
            <p class="hero-desc">
                Explore healthcare educational information through intelligent document retrieval
                and local AI-powered answers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="disclaimer-banner">
            <strong>&#9432; Educational Disclaimer:</strong> {html.escape(MEDICAL_DISCLAIMER)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _process_knowledge_base() -> None:
    """Run Phase 1 (document loading, chunking, embedding, and FAISS indexing)."""
    st.session_state.kb_error_message = ""
    st.session_state.kb_status_message = ""
    st.session_state.kb_warnings = []

    current_fingerprint = _compute_data_fingerprint(DATA_DIR)
    if (
        st.session_state.kb_ready
        and st.session_state.faiss_index is not None
        and current_fingerprint
        and current_fingerprint == st.session_state.kb_fingerprint
    ):
        st.session_state.kb_status_message = (
            "Knowledge base is already processed and unchanged for this session. "
            "Reusing existing embeddings and FAISS index."
        )
        return

    progress_bar = st.progress(0, text="Starting healthcare knowledge processing...")
    try:
        progress_bar.progress(20, text="Loading and cleaning .txt healthcare documents...")
        processed = load_and_process_documents(
            data_dir=DATA_DIR,
            chunk_size=100,
            overlap=20,
        )
        chunks = processed["chunks"]
        st.session_state.kb_warnings = processed["warnings"]

        progress_bar.progress(
            50,
            text=f"Loading embedding model ({EMBEDDING_MODEL_NAME})...",
        )
        embedding_model = get_cached_embedding_model()

        progress_bar.progress(
            75,
            text=f"Generating normalized embeddings for {len(chunks)} chunks...",
        )
        embeddings = generate_chunk_embeddings(chunks, model=embedding_model)

        progress_bar.progress(90, text="Building in-memory FAISS IndexFlatIP...")
        faiss_index = create_faiss_index(embeddings)
        vector_count = get_index_vector_count(faiss_index)

        st.session_state.chunks = chunks
        st.session_state.total_documents = processed["total_documents"]
        st.session_state.total_chunks = processed["total_chunks"]
        st.session_state.total_vectors = vector_count
        st.session_state.faiss_index = faiss_index
        st.session_state.kb_fingerprint = current_fingerprint
        st.session_state.kb_ready = True
        st.session_state.kb_status_message = (
            f"Processed {processed['total_documents']} healthcare documents into "
            f"{processed['total_chunks']} chunks and {vector_count} indexed vectors."
        )
        progress_bar.progress(100, text="Healthcare knowledge base ready!")
    except (DocumentProcessingError, EmbeddingError, VectorStoreError) as exc:
        st.session_state.kb_ready = False
        st.session_state.faiss_index = None
        st.session_state.kb_error_message = str(exc)
        progress_bar.empty()
    except Exception as exc:
        st.session_state.kb_ready = False
        st.session_state.faiss_index = None
        st.session_state.kb_error_message = (
            f"Unexpected error while processing knowledge base: {exc}"
        )
        progress_bar.empty()


def _render_knowledge_base_section() -> None:
    """Display Knowledge Base metrics, processing button, and status alerts."""
    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">&#128218; Knowledge Base</div>
            <div class="section-sub">
                Index the local educational <code>.txt</code> files in <code>data/</code> into an
                in-memory FAISS vector store. Restarting the app requires reprocessing.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        status_html = (
            '<span class="status-pill-ready">Ready</span>'
            if st.session_state.kb_ready
            else '<span class="status-pill-pending">Not Processed</span>'
        )
        st.markdown(
            f"""
            <div class="metric-tile">
                <div class="metric-label">Knowledge Status</div>
                <div class="metric-value">{status_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-tile">
                <div class="metric-label">Total Documents</div>
                <div class="metric-value">{st.session_state.total_documents}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="metric-tile">
                <div class="metric-label">Total Text Chunks</div>
                <div class="metric-value">{st.session_state.total_chunks}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="metric-tile">
                <div class="metric-label">Indexed Vectors</div>
                <div class="metric-value">{st.session_state.total_vectors}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    btn_col, _ = st.columns([1.4, 2.6])
    with btn_col:
        if st.button(
            "Process Healthcare Knowledge",
            type="primary",
            use_container_width=True,
        ):
            _process_knowledge_base()
            st.rerun()

    if st.session_state.kb_status_message:
        st.success(st.session_state.kb_status_message)
    if st.session_state.kb_error_message:
        st.error(st.session_state.kb_error_message)
    for warning_msg in st.session_state.kb_warnings:
        st.warning(warning_msg)


def _render_sidebar() -> None:
    """Render settings, local Ollama status, and quick example questions."""
    with st.sidebar:
        st.markdown("### &#9881; Retrieval Settings")
        st.session_state.similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.10,
            max_value=0.80,
            value=float(st.session_state.similarity_threshold),
            step=0.05,
            help=(
                "Minimum cosine similarity score required for a chunk to be used. "
                "Higher values reject off-topic questions more strictly."
            ),
        )
        st.caption(f"Top-K chunks retrieved: **{DEFAULT_TOP_K}**")
        st.caption(f"Embedding model: `{EMBEDDING_MODEL_NAME}`")
        st.caption(f"Local LLM: `{DEFAULT_MODEL_NAME}` via Ollama")

        st.divider()
        st.markdown("### &#128421; Local Ollama Status")
        if st.button("Check Ollama Connection", use_container_width=True):
            st.session_state.ollama_status = check_ollama_status(DEFAULT_MODEL_NAME)

        if st.session_state.ollama_status is not None:
            is_ok, status_msg = st.session_state.ollama_status
            if is_ok:
                st.success(status_msg)
            else:
                st.warning(status_msg)
        else:
            st.info("Click above to verify that Ollama and Llama 3.2 are running locally.")

        st.divider()
        st.markdown("### &#128161; Example Questions")
        for idx, example in enumerate(EXAMPLE_QUESTIONS):
            if st.button(example, key=f"example_q_{idx}", use_container_width=True):
                st.session_state.pending_question = example
                st.rerun()

        st.divider()
        st.caption(
            "Note: This version uses an in-memory FAISS index. Restarting the Streamlit "
            "server clears the index until you click **Process Healthcare Knowledge** again."
        )


def _render_sources(sources: List[Dict[str, object]]) -> None:
    """Display retrieved source references beneath an assistant response."""
    if not sources:
        return

    with st.expander(f"View Retrieved Sources ({len(sources)})", expanded=True):
        for src in sources:
            source_file = html.escape(str(src.get("source_file", "Unknown")))
            source_name = html.escape(str(src.get("source_name", "Unknown Source")))
            source_url = str(src.get("source_url", "")).strip()
            last_reviewed = html.escape(str(src.get("last_reviewed", "")))
            passage = html.escape(str(src.get("text", "")))
            score = float(src.get("score", 0.0))

            if source_url:
                safe_url = html.escape(source_url, quote=True)
                url_html = (
                    f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">'
                    f"{html.escape(source_url)}</a>"
                )
            else:
                url_html = "Not provided"

            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span class="source-title">&#128196; {source_file} &mdash; {source_name}</span>
                        <span class="score-badge">Similarity: {score:.4f}</span>
                    </div>
                    <div class="source-meta">
                        <strong>Source URL:</strong> {url_html}<br/>
                        <strong>Review Status:</strong> {last_reviewed}
                    </div>
                    <div class="source-passage">{passage}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _handle_user_question(user_question: str) -> None:
    """Run Phase 2 (embedding, FAISS retrieval, safety check, and Ollama generation)."""
    cleaned = (user_question or "").strip()
    if not cleaned:
        st.warning("Please enter a non-empty healthcare question.")
        return

    if not st.session_state.kb_ready or st.session_state.faiss_index is None:
        st.warning(
            "Please click **Process Healthcare Knowledge** above before asking questions."
        )
        return

    prior_history = list(st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "user", "content": cleaned})

    with st.chat_message("user"):
        st.markdown(cleaned)

    with st.chat_message("assistant"):
        with st.spinner("Searching healthcare knowledge base and generating answer..."):
            try:
                embedding_model = get_cached_embedding_model()
                retrieval_query = build_contextual_query(cleaned, prior_history)

                retrieved_chunks = retrieve_relevant_chunks(
                    question=retrieval_query,
                    index=st.session_state.faiss_index,
                    chunks=st.session_state.chunks,
                    model=embedding_model,
                    top_k=DEFAULT_TOP_K,
                    similarity_threshold=float(st.session_state.similarity_threshold),
                )

                result = generate_answer(
                    question=cleaned,
                    retrieved_chunks=retrieved_chunks,
                    chat_history=prior_history,
                    model_name=DEFAULT_MODEL_NAME,
                )

                answer_text = str(result["answer"])
                sources = list(result.get("sources", []))

                st.markdown(answer_text)
                _render_sources(sources)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources,
                    }
                )
            except (RetrievalError, AnswerGenerationError, EmbeddingError) as exc:
                error_msg = str(exc)
                st.error(error_msg)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": f"Error: {error_msg}",
                        "sources": [],
                    }
                )
            except Exception as exc:
                error_msg = f"Unexpected error while answering your question: {exc}"
                st.error(error_msg)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": f"Error: {error_msg}",
                        "sources": [],
                    }
                )


def _render_chat_section() -> None:
    """Render the chat interface, history, clear button, and input box."""
    header_col, clear_col = st.columns([3.2, 0.8])
    with header_col:
        st.markdown(
            """
            <div class="section-heading" style="margin-top: 0.5rem;">
                &#128172; Ask Healthcare Questions
            </div>
            <div class="section-sub">
                Ask questions about diabetes, blood pressure, nutrition, heart health, or
                respiratory health, and ask follow-up questions anytime.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with clear_col:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.pending_question = None
            st.rerun()

    if not st.session_state.chat_history and not st.session_state.pending_question:
        st.info(
            "Click **Process Healthcare Knowledge** above, then type a question below or pick "
            "an example question from the sidebar."
        )

    for message in st.session_state.chat_history:
        role = message.get("role", "assistant")
        content = str(message.get("content", ""))
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant":
                _render_sources(message.get("sources", []))

    pending = st.session_state.pending_question
    if pending:
        st.session_state.pending_question = None
        _handle_user_question(pending)

    user_input = st.chat_input("Ask a healthcare educational question...")
    if user_input is not None:
        _handle_user_question(user_input)


def main() -> None:
    """Entry point for the Streamlit Healthcare Knowledge Navigator app."""
    st.set_page_config(
        page_title="Healthcare Knowledge Navigator",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_session_state()
    _inject_custom_css()
    _render_sidebar()
    _render_hero_and_disclaimer()
    _render_knowledge_base_section()
    st.divider()
    _render_chat_section()


if __name__ == "__main__":
    main()
