"""
rag.py
======
Core Retrieval-Augmented Generation pipeline for the Gym Business Chatbot.

Responsibilities:
    - Load and parse uploaded PDF files (single or multiple).
    - Split documents into overlapping chunks.
    - Coordinate embeddings + vector store to build/reload the knowledge base.
    - Retrieve relevant chunks for a question and query the LLM.
    - Return a structured answer including sources and a confidence score.

Author: Gym RAG Chatbot Team
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings import EmbeddingModel
from llm import GymLLM, LLMClientError, build_context_string
from utils import clean_text, get_env_var, get_logger, timed

logger = get_logger(__name__)

FALLBACK_ANSWER = "I don't know based on the provided documents."


@dataclass
class SourceChunk:
    """Represents a single retrieved chunk shown to the user as a citation."""
    content: str
    source_file: str
    page: Optional[int]
    relevance_score: float  # 0.0 - 1.0, higher = more relevant


@dataclass
class RAGResponse:
    """Structured result returned by the RAG pipeline for a single question."""
    answer: str
    sources: List[SourceChunk] = field(default_factory=list)
    confidence: float = 0.0  # aggregate confidence, 0.0 - 1.0
    found_answer: bool = True


class GymRAGPipeline:
    """
    High-level orchestrator that ties together PDF loading, chunking,
    embeddings, vector storage, and LLM generation into a single,
    easy-to-use interface for the Streamlit app.
    """

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_store_manager: Optional["VectorStoreManager"] = None,  # noqa: F821
        llm: Optional[GymLLM] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> None:
        # Local import to avoid a circular import at module load time.
        from vector_store import VectorStoreManager

        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store_manager = vector_store_manager or VectorStoreManager(
            embedding_model=self.embedding_model
        )
        self.llm = llm  # LLM is optional at init time; may be created lazily by the UI

        self.chunk_size = int(chunk_size or get_env_var("CHUNK_SIZE", default=800))
        self.chunk_overlap = int(chunk_overlap or get_env_var("CHUNK_OVERLAP", default=120))
        self.top_k = int(top_k or get_env_var("RETRIEVAL_TOP_K", default=4))

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # --------------------------------------------------------------------
    # PDF loading & chunking
    # --------------------------------------------------------------------

    @timed
    def load_pdfs(self, pdf_paths: List[str]) -> List[Document]:
        """
        Load one or multiple PDF files into LangChain Document objects
        (one Document per page), cleaning extracted text along the way.

        Args:
            pdf_paths: List of file paths to PDF files.

        Returns:
            List of Document objects with metadata: {source, page}.

        Raises:
            ValueError: If no valid PDFs could be loaded.
        """
        all_documents: List[Document] = []

        for pdf_path in pdf_paths:
            path = Path(pdf_path)
            if not path.exists() or path.suffix.lower() != ".pdf":
                logger.warning("Skipping invalid PDF path: %s", pdf_path)
                continue

            try:
                loader = PyPDFLoader(str(path))
                pages = loader.load()
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to load PDF '%s': %s", path.name, exc)
                continue

            for page_doc in pages:
                cleaned = clean_text(page_doc.page_content)
                if not cleaned:
                    continue
                page_doc.page_content = cleaned
                # Normalize metadata: always store just the filename (not full path)
                page_doc.metadata["source"] = path.name
                page_doc.metadata.setdefault("page", page_doc.metadata.get("page", 0))
                all_documents.append(page_doc)

            logger.info("Loaded %d pages from '%s'", len(pages), path.name)

        if not all_documents:
            raise ValueError(
                "No readable content was found in the uploaded PDF(s). "
                "Please check that the files are valid, text-based PDFs."
            )

        return all_documents

    @timed
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split loaded page-level Documents into smaller overlapping chunks
        suitable for embedding and retrieval.

        Args:
            documents: Page-level Document objects from load_pdfs().

        Returns:
            List of chunked Document objects with preserved metadata.
        """
        chunks = self.text_splitter.split_documents(documents)
        logger.info("Split %d pages into %d chunks.", len(documents), len(chunks))
        return chunks

    # --------------------------------------------------------------------
    # Knowledge base construction
    # --------------------------------------------------------------------

    @timed
    def build_knowledge_base(self, pdf_paths: List[str], rebuild: bool = True) -> int:
        """
        Full pipeline step: load PDFs -> clean -> chunk -> embed -> persist.

        Args:
            pdf_paths: Paths to uploaded PDF files.
            rebuild: If True, wipes any existing vector store first (fresh
                     build). If False, adds to the existing store.

        Returns:
            Number of chunks indexed.
        """
        documents = self.load_pdfs(pdf_paths)
        chunks = self.split_documents(documents)

        if rebuild:
            self.vector_store_manager.reset()
            self.vector_store_manager.build_from_documents(chunks)
        else:
            if self.vector_store_manager.store is None:
                if self.vector_store_manager.store_exists():
                    self.vector_store_manager.load_existing()
                else:
                    self.vector_store_manager.build_from_documents(chunks)
                    return len(chunks)
            self.vector_store_manager.add_documents(chunks)

        return len(chunks)

    def load_existing_knowledge_base(self) -> bool:
        """
        Reload a previously persisted vector store without recomputing
        embeddings.

        Returns:
            True if an existing store was found and loaded, False otherwise.
        """
        if self.vector_store_manager.store_exists():
            self.vector_store_manager.load_existing()
            return True
        return False

    # --------------------------------------------------------------------
    # Question answering
    # --------------------------------------------------------------------

    @timed
    def ask(self, question: str, top_k: Optional[int] = None) -> RAGResponse:
        """
        Answer a question using retrieval-augmented generation.

        Args:
            question: The user's natural-language question.
            top_k: Override the default number of chunks to retrieve.

        Returns:
            A RAGResponse with the answer, source citations, and confidence.
        """
        if self.llm is None:
            raise RuntimeError(
                "LLM is not initialized. Provide an HF_TOKEN and construct a "
                "GymLLM instance before calling ask()."
            )
        if self.vector_store_manager.store is None:
            raise RuntimeError(
                "Knowledge base is not built or loaded yet. Call "
                "build_knowledge_base() or load_existing_knowledge_base() first."
            )

        k = top_k or self.top_k
        question = question.strip()
        if not question:
            return RAGResponse(answer=FALLBACK_ANSWER, sources=[], confidence=0.0, found_answer=False)

        results = self.vector_store_manager.similarity_search_with_scores(question, k=k)

        if not results:
            return RAGResponse(answer=FALLBACK_ANSWER, sources=[], confidence=0.0, found_answer=False)

        sources: List[SourceChunk] = []
        chunk_texts: List[str] = []
        for doc, score in results:
            # Chroma's relevance score is already roughly in [0, 1] (higher = better)
            confidence = max(0.0, min(1.0, float(score)))
            sources.append(
                SourceChunk(
                    content=doc.page_content,
                    source_file=doc.metadata.get("source", "unknown.pdf"),
                    page=doc.metadata.get("page"),
                    relevance_score=confidence,
                )
            )
            chunk_texts.append(doc.page_content)

        context = build_context_string(chunk_texts)

        try:
            answer = self.llm.generate_answer(question=question, context=context)
        except LLMClientError as exc:
            logger.error("LLM generation failed: %s", exc)
            return RAGResponse(
                answer=f"⚠️ Error contacting the language model: {exc}",
                sources=sources,
                confidence=0.0,
                found_answer=False,
            )

        found = FALLBACK_ANSWER.lower() not in answer.lower()
        avg_confidence = (
            sum(s.relevance_score for s in sources) / len(sources) if sources else 0.0
        )

        return RAGResponse(
            answer=answer,
            sources=sources if found else [],
            confidence=avg_confidence if found else 0.0,
            found_answer=found,
        )
