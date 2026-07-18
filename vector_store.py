"""
vector_store.py
================
Manages the persistent ChromaDB vector store: creating it from document
chunks, reloading an existing store without recomputing embeddings, and
performing similarity search for retrieval.

Author: Gym RAG Chatbot Team
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document

from embeddings import EmbeddingModel
from utils import ensure_dir, get_env_var, get_logger, timed

logger = get_logger(__name__)


class VectorStoreManager:
    """
    Object-oriented wrapper around a persistent Chroma collection.

    Responsibilities:
        - Build a new vector store from a list of LangChain Documents.
        - Reload an existing on-disk vector store (no re-embedding needed).
        - Add new documents to an existing store (incremental indexing).
        - Run similarity search (with scores) for retrieval.
        - Report basic stats (document count, etc.) for the UI.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory or get_env_var(
            "CHROMA_PERSIST_DIR", default="./chroma_db"
        )
        self.collection_name = collection_name or get_env_var(
            "CHROMA_COLLECTION_NAME", default="gym_knowledge_base"
        )

        ensure_dir(self.persist_directory)
        self._store: Optional[Chroma] = None

    # --------------------------------------------------------------------
    # Store lifecycle
    # --------------------------------------------------------------------

    def store_exists(self) -> bool:
        """
        Check whether a persisted Chroma store already exists on disk
        (i.e. it has at least one sqlite/parquet file written).

        Returns:
            True if a persisted store appears to exist, else False.
        """
        persist_path = Path(self.persist_directory)
        if not persist_path.exists():
            return False
        # Chroma (sqlite-backed) writes a chroma.sqlite3 file at minimum.
        return any(persist_path.iterdir())

    @timed
    def load_existing(self) -> Chroma:
        """
        Reload an existing persisted vector store WITHOUT recomputing
        embeddings for documents already indexed.

        Returns:
            The loaded Chroma vector store instance.
        """
        logger.info("Reloading existing Chroma store from '%s'", self.persist_directory)
        self._store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_model.langchain_embeddings,
            persist_directory=self.persist_directory,
        )
        count = self.count()
        logger.info("Reloaded vector store with %d chunks.", count)
        return self._store

    @timed
    def build_from_documents(self, documents: List[Document]) -> Chroma:
        """
        Build a brand-new persistent vector store from a list of Documents,
        embedding each chunk and storing it in ChromaDB.

        Args:
            documents: LangChain Document objects (already chunked), each
                       with `page_content` and `metadata` (source, page, etc.)

        Returns:
            The newly created Chroma vector store instance.
        """
        if not documents:
            raise ValueError("Cannot build a vector store from an empty document list.")

        logger.info(
            "Building new Chroma store with %d chunks at '%s'",
            len(documents),
            self.persist_directory,
        )
        self._store = Chroma.from_documents(
            documents=documents,
            embedding=self.embedding_model.langchain_embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )
        logger.info("Vector store built and persisted successfully.")
        return self._store

    @timed
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add additional documents to an already-loaded/created store
        (incremental indexing — used when uploading more PDFs later).

        Args:
            documents: New chunks to add to the existing collection.
        """
        if self._store is None:
            raise RuntimeError(
                "Vector store is not initialized. Call build_from_documents() "
                "or load_existing() first."
            )
        if not documents:
            logger.warning("add_documents() called with an empty list; skipping.")
            return

        self._store.add_documents(documents)
        logger.info("Added %d new chunks to the existing vector store.", len(documents))

    def reset(self) -> None:
        """
        Completely wipe the persisted vector store from disk. Useful when the
        user wants to rebuild the knowledge base from scratch.
        """
        self._store = None
        persist_path = Path(self.persist_directory)
        if persist_path.exists():
            shutil.rmtree(persist_path)
            logger.info("Deleted existing vector store at '%s'.", persist_path)
        ensure_dir(self.persist_directory)

    # --------------------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------------------

    @timed
    def similarity_search_with_scores(
        self, query: str, k: int = 4
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve the top-k most relevant chunks for a query, along with
        their similarity/distance scores.

        Args:
            query: The user's natural-language question.
            k: Number of chunks to retrieve.

        Returns:
            List of (Document, score) tuples, ordered by relevance
            (lower distance / higher similarity first, depending on Chroma's
            underlying metric — we normalize to a 0-1 "confidence" in rag.py).
        """
        if self._store is None:
            raise RuntimeError(
                "Vector store is not initialized. Build or load it before querying."
            )
        return self._store.similarity_search_with_relevance_scores(query, k=k)

    def count(self) -> int:
        """
        Return the number of chunks currently stored in the collection.

        Returns:
            Integer count of stored vectors (0 if store isn't initialized).
        """
        if self._store is None:
            return 0
        try:
            return self._store._collection.count()  # noqa: SLF001 (Chroma has no public count() API)
        except Exception:  # noqa: BLE001
            return 0

    @property
    def store(self) -> Optional[Chroma]:
        """Expose the underlying Chroma instance (read-only access)."""
        return self._store
