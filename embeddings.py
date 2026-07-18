"""
embeddings.py
=============
Wraps the Sentence-Transformers embedding model (all-MiniLM-L6-v2) used to
turn text chunks into vectors for storage in / retrieval from ChromaDB.

Embeddings run 100% locally (no API key required), which keeps the RAG
pipeline fast and free to run in Google Colab or on a local machine.

Author: Gym RAG Chatbot Team
"""

from __future__ import annotations

from typing import List

from langchain_huggingface import HuggingFaceEmbeddings

from utils import get_env_var, get_logger, timed

logger = get_logger(__name__)


class EmbeddingModel:
    """
    Thin wrapper around LangChain's HuggingFaceEmbeddings so the rest of the
    codebase depends on a single, swappable abstraction instead of directly
    on LangChain internals.
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Args:
            model_name: Hugging Face model repo id for a Sentence-Transformers
                        model. Defaults to EMBEDDING_MODEL env var, or
                        'sentence-transformers/all-MiniLM-L6-v2'.
        """
        self.model_name = model_name or get_env_var(
            "EMBEDDING_MODEL", default="sentence-transformers/all-MiniLM-L6-v2"
        )

        logger.info("Loading embedding model: %s", self.model_name)
        try:
            self._model = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load embedding model '%s': %s", self.model_name, exc)
            raise RuntimeError(
                f"Could not load embedding model '{self.model_name}'. "
                f"Check your internet connection and model name."
            ) from exc

        logger.info("Embedding model loaded successfully.")

    @property
    def langchain_embeddings(self) -> HuggingFaceEmbeddings:
        """Expose the underlying LangChain embeddings object (needed by Chroma)."""
        return self._model

    @timed
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of text chunks.

        Args:
            texts: List of raw text chunks.

        Returns:
            List of embedding vectors (one per input text).
        """
        if not texts:
            return []
        return self._model.embed_documents(texts)

    @timed
    def embed_query(self, text: str) -> List[float]:
        """
        Generate an embedding for a single query string.

        Args:
            text: The user's question.

        Returns:
            Embedding vector for the query.
        """
        return self._model.embed_query(text)
