"""
app.py
======
Streamlit frontend for the Gym Business RAG Chatbot.

Run with:
    streamlit run app.py

Author: Gym RAG Chatbot Team
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from embeddings import EmbeddingModel
from llm import GymLLM
from rag import GymRAGPipeline
from utils import ConfigError, ensure_dir, get_logger, load_environment

logger = get_logger(__name__)

# ------------------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title="Gym Business RAG Chatbot",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = ensure_dir("./data")

# ------------------------------------------------------------------------------
# Custom CSS — modern, clean UI
# ------------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
    .main-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 1rem 0 0.5rem 0;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ff512f, #dd2476);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .subtitle {
        color: #8a8a8a;
        font-size: 0.95rem;
        margin-top: -0.5rem;
        margin-bottom: 1.5rem;
    }
    .source-card {
        background: #f7f7f9;
        border-left: 4px solid #dd2476;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.88rem;
    }
    .source-card .source-title {
        font-weight: 700;
        color: #dd2476;
        margin-bottom: 0.25rem;
    }
    .confidence-badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        color: white;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# Session state initialization
# ------------------------------------------------------------------------------

def init_session_state() -> None:
    defaults = {
        "chat_history": [],       # list of {"role": "user"/"assistant", "content": str, "sources": [...]}
        "pipeline": None,         # GymRAGPipeline instance
        "kb_ready": False,        # whether the knowledge base is built/loaded
        "env_loaded": False,
        "hf_token_ok": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

if not st.session_state.env_loaded:
    load_environment()
    st.session_state.env_loaded = True


# ------------------------------------------------------------------------------
# Cached resource loaders (avoid re-loading the embedding model every rerun)
# ------------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_pipeline() -> GymRAGPipeline:
    """Create (once) the RAG pipeline with an embedding model + vector store."""
    embedding_model = EmbeddingModel()
    return GymRAGPipeline(embedding_model=embedding_model)


def get_llm() -> GymLLM | None:
    """Lazily create the LLM client; returns None (with an error) if HF_TOKEN is missing."""
    try:
        return GymLLM()
    except ConfigError as exc:
        st.session_state.hf_token_ok = False
        st.sidebar.error(f"⚠️ {exc}")
        return None


# ------------------------------------------------------------------------------
# Sidebar — logo, uploader, build KB, settings
# ------------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 0.5rem 0 1rem 0;">
            <div style="font-size: 3.2rem;">🏋️‍♂️</div>
            <div style="font-weight:800; font-size:1.1rem;">IronCore Gym</div>
            <div style="color:#8a8a8a; font-size:0.8rem;">AI Knowledge Assistant</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more gym PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="E.g. Pricing, Membership Policy, Trainer Profiles, FAQ, Services",
    )

    rebuild_choice = st.radio(
        "Knowledge base mode",
        options=["Rebuild from scratch", "Add to existing knowledge base"],
        index=0,
        help="Rebuild wipes the current vector store; Add keeps existing chunks and appends new ones.",
    )

    build_clicked = st.button("🔧 Build Knowledge Base", use_container_width=True, type="primary")

    st.divider()

    st.subheader("💾 Existing Knowledge Base")
    load_existing_clicked = st.button(
        "♻️ Reload Existing Vector DB", use_container_width=True,
        help="Reload a previously persisted ChromaDB without recomputing embeddings.",
    )

    st.divider()
    with st.expander("⚙️ Advanced Settings"):
        top_k = st.slider("Chunks to retrieve (top-k)", min_value=1, max_value=10, value=4)

    st.divider()
    if st.session_state.kb_ready and st.session_state.pipeline is not None:
        chunk_count = st.session_state.pipeline.vector_store_manager.count()
        st.success(f"✅ Knowledge base ready — {chunk_count} chunks indexed.")
    else:
        st.info("ℹ️ No knowledge base loaded yet.")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ------------------------------------------------------------------------------
# Main header
# ------------------------------------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <div style="font-size:2.4rem;">🏋️</div>
        <h1>Gym Business RAG Chatbot</h1>
    </div>
    <div class="subtitle">Ask anything about pricing, membership policies, trainers, services, and FAQs — answered strictly from your uploaded documents.</div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# Handle: Build Knowledge Base
# ------------------------------------------------------------------------------

if build_clicked:
    if not uploaded_files:
        st.sidebar.error("Please upload at least one PDF file first.")
    else:
        with st.spinner("📚 Reading PDFs, generating embeddings, and building the vector store..."):
            try:
                pipeline = get_pipeline()

                # Save uploaded files to a temp dir (and to ./data for persistence/reference)
                saved_paths = []
                for uploaded_file in uploaded_files:
                    dest_path = DATA_DIR / uploaded_file.name
                    with open(dest_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    saved_paths.append(str(dest_path))

                rebuild = rebuild_choice == "Rebuild from scratch"
                num_chunks = pipeline.build_knowledge_base(saved_paths, rebuild=rebuild)

                # Attach LLM lazily (requires HF_TOKEN)
                if pipeline.llm is None:
                    pipeline.llm = get_llm()

                st.session_state.pipeline = pipeline
                st.session_state.kb_ready = True

                st.success(
                    f"✅ Knowledge base built successfully! Indexed {num_chunks} chunks "
                    f"from {len(saved_paths)} PDF file(s)."
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed to build knowledge base")
                st.error(f"❌ Failed to build knowledge base: {exc}")

# ------------------------------------------------------------------------------
# Handle: Reload existing vector DB
# ------------------------------------------------------------------------------

if load_existing_clicked:
    with st.spinner("♻️ Reloading existing vector database..."):
        try:
            pipeline = get_pipeline()
            found = pipeline.load_existing_knowledge_base()
            if not found:
                st.warning(
                    "⚠️ No existing vector database was found on disk. "
                    "Please build a new knowledge base first."
                )
            else:
                if pipeline.llm is None:
                    pipeline.llm = get_llm()
                st.session_state.pipeline = pipeline
                st.session_state.kb_ready = True
                st.success(
                    f"✅ Reloaded existing knowledge base with "
                    f"{pipeline.vector_store_manager.count()} chunks (no re-embedding needed)."
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to reload knowledge base")
            st.error(f"❌ Failed to reload knowledge base: {exc}")


# ------------------------------------------------------------------------------
# Chat interface
# ------------------------------------------------------------------------------

chat_container = st.container()

with chat_container:
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and turn.get("sources"):
                with st.expander(f"📚 View {len(turn['sources'])} source chunk(s)"):
                    for i, src in enumerate(turn["sources"], start=1):
                        conf_pct = int(src["relevance_score"] * 100)
                        badge_color = (
                            "#2ecc71" if conf_pct >= 70 else "#f39c12" if conf_pct >= 40 else "#e74c3c"
                        )
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <div class="source-title">Source {i}: {src['source_file']}
                                    (page {src['page']})
                                    <span class="confidence-badge" style="background:{badge_color};">
                                        {conf_pct}% relevant
                                    </span>
                                </div>
                                <div>{src['content'][:400]}{'...' if len(src['content']) > 400 else ''}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

question = st.chat_input("Ask a question about the gym (pricing, policies, trainers, services)...")

if question:
    st.session_state.chat_history.append({"role": "user", "content": question, "sources": []})
    with chat_container:
        with st.chat_message("user"):
            st.markdown(question)

    if not st.session_state.kb_ready or st.session_state.pipeline is None:
        error_msg = (
            "⚠️ Please build or reload a knowledge base first using the sidebar "
            "before asking questions."
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": error_msg, "sources": []}
        )
        with chat_container:
            with st.chat_message("assistant"):
                st.markdown(error_msg)
    else:
        pipeline = st.session_state.pipeline
        if pipeline.llm is None:
            pipeline.llm = get_llm()

        if pipeline.llm is None:
            error_msg = "⚠️ Language model is not configured. Please set HF_TOKEN in your .env file."
            st.session_state.chat_history.append(
                {"role": "assistant", "content": error_msg, "sources": []}
            )
            with chat_container:
                with st.chat_message("assistant"):
                    st.error(error_msg)
        else:
            with chat_container:
                with st.chat_message("assistant"):
                    with st.spinner("🔍 Retrieving relevant chunks and generating an answer..."):
                        try:
                            response = pipeline.ask(question, top_k=top_k)
                            st.markdown(response.answer)

                            sources_serialized = [
                                {
                                    "source_file": s.source_file,
                                    "page": s.page,
                                    "relevance_score": s.relevance_score,
                                    "content": s.content,
                                }
                                for s in response.sources
                            ]

                            if sources_serialized:
                                conf_pct = int(response.confidence * 100)
                                st.caption(f"🎯 Overall confidence: {conf_pct}%")
                                with st.expander(f"📚 View {len(sources_serialized)} source chunk(s)"):
                                    for i, src in enumerate(sources_serialized, start=1):
                                        st.markdown(
                                            f"**Source {i}: {src['source_file']} (page {src['page']})** "
                                            f"— {int(src['relevance_score']*100)}% relevant"
                                        )
                                        st.text(src["content"][:400])

                            st.session_state.chat_history.append(
                                {
                                    "role": "assistant",
                                    "content": response.answer,
                                    "sources": sources_serialized,
                                }
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.exception("Error answering question")
                            err = f"❌ An error occurred while answering: {exc}"
                            st.error(err)
                            st.session_state.chat_history.append(
                                {"role": "assistant", "content": err, "sources": []}
                            )

# ------------------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------------------

st.divider()
st.caption(
    "🏋️ Gym Business RAG Chatbot — powered by LangChain, ChromaDB, Sentence-Transformers, "
    "and the Hugging Face Inference API. Answers are strictly grounded in your uploaded documents."
)
