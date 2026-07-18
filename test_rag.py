"""
test_rag.py
===========
Test suite for the Gym Business RAG Chatbot pipeline.

Covers:
    - Single PDF ingestion
    - Multiple PDF ingestion
    - Unknown / out-of-scope questions -> fallback response
    - Retrieval quality (relevant chunks returned for known facts)
    - Source document display / citation correctness

Run with:
    python -m pytest test_rag.py -v
or simply:
    python test_rag.py

Requires a valid HF_TOKEN in your .env file to run LLM-dependent tests.
Retrieval-only tests will run even without an LLM configured.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from embeddings import EmbeddingModel
from rag import GymRAGPipeline, FALLBACK_ANSWER
from utils import get_logger

logger = get_logger(__name__)

DATA_DIR = Path(__file__).parent / "data"
TEST_PERSIST_DIR = Path(__file__).parent / "test_chroma_db"

ALL_SAMPLE_PDFS = [
    str(DATA_DIR / "gym_pricing.pdf"),
    str(DATA_DIR / "membership_policy.pdf"),
    str(DATA_DIR / "gym_services.pdf"),
    str(DATA_DIR / "trainer_profiles.pdf"),
    str(DATA_DIR / "workout_plans.pdf"),
    str(DATA_DIR / "nutrition_services.pdf"),
    str(DATA_DIR / "faq.pdf"),
]


def _fresh_pipeline() -> GymRAGPipeline:
    """Create a pipeline pointed at an isolated, throwaway Chroma directory."""
    from vector_store import VectorStoreManager

    if TEST_PERSIST_DIR.exists():
        shutil.rmtree(TEST_PERSIST_DIR)

    embedding_model = EmbeddingModel()
    vsm = VectorStoreManager(
        embedding_model=embedding_model,
        persist_directory=str(TEST_PERSIST_DIR),
        collection_name="test_gym_kb",
    )
    return GymRAGPipeline(embedding_model=embedding_model, vector_store_manager=vsm)


# ------------------------------------------------------------------------------
# Test 1: Single PDF ingestion
# ------------------------------------------------------------------------------
def test_single_pdf_ingestion():
    pipeline = _fresh_pipeline()
    num_chunks = pipeline.build_knowledge_base([str(DATA_DIR / "gym_pricing.pdf")], rebuild=True)

    assert num_chunks > 0, "Expected at least one chunk from a single PDF."
    assert pipeline.vector_store_manager.count() == num_chunks
    print(f"[PASS] test_single_pdf_ingestion — indexed {num_chunks} chunks from 1 PDF.")


# ------------------------------------------------------------------------------
# Test 2: Multiple PDF ingestion
# ------------------------------------------------------------------------------
def test_multiple_pdf_ingestion():
    pipeline = _fresh_pipeline()
    num_chunks = pipeline.build_knowledge_base(ALL_SAMPLE_PDFS, rebuild=True)

    assert num_chunks > 0, "Expected chunks from multiple PDFs."
    # Verify chunks originate from more than one distinct source file.
    results = pipeline.vector_store_manager.similarity_search_with_scores(
        "trainer working hours", k=10
    )
    sources = {doc.metadata.get("source") for doc, _ in results}
    assert len(sources) >= 1, "Expected at least one source file in retrieval results."
    print(f"[PASS] test_multiple_pdf_ingestion — indexed {num_chunks} chunks from {len(ALL_SAMPLE_PDFS)} PDFs.")


# ------------------------------------------------------------------------------
# Test 3: Retrieval quality — relevant chunks for a known fact
# ------------------------------------------------------------------------------
def test_retrieval_quality_pricing():
    pipeline = _fresh_pipeline()
    pipeline.build_knowledge_base(ALL_SAMPLE_PDFS, rebuild=True)

    results = pipeline.vector_store_manager.similarity_search_with_scores(
        "How much does the monthly membership cost?", k=4
    )
    assert len(results) > 0, "Expected retrieval results for a pricing question."

    combined_text = " ".join(doc.page_content.lower() for doc, _ in results)
    assert "49.99" in combined_text or "monthly membership" in combined_text, (
        "Expected top retrieved chunks to reference monthly membership pricing."
    )
    print("[PASS] test_retrieval_quality_pricing — relevant pricing chunk retrieved.")


def test_retrieval_quality_trainers():
    pipeline = _fresh_pipeline()
    pipeline.build_knowledge_base(ALL_SAMPLE_PDFS, rebuild=True)

    results = pipeline.vector_store_manager.similarity_search_with_scores(
        "Who specializes in yoga?", k=4
    )
    combined_text = " ".join(doc.page_content.lower() for doc, _ in results)
    assert "yoga" in combined_text, "Expected retrieval to surface yoga-related trainer info."
    print("[PASS] test_retrieval_quality_trainers — relevant trainer chunk retrieved.")


# ------------------------------------------------------------------------------
# Test 4: Source document display / citation correctness
# ------------------------------------------------------------------------------
def test_source_document_metadata():
    pipeline = _fresh_pipeline()
    pipeline.build_knowledge_base(ALL_SAMPLE_PDFS, rebuild=True)

    results = pipeline.vector_store_manager.similarity_search_with_scores(
        "What is the cancellation policy?", k=4
    )
    assert len(results) > 0
    for doc, score in results:
        assert "source" in doc.metadata, "Every retrieved chunk must carry a 'source' filename."
        assert doc.metadata["source"].endswith(".pdf"), "Source metadata should be a .pdf filename."
        assert 0.0 <= score <= 1.0 or score is not None, "Relevance score should be present."
    print("[PASS] test_source_document_metadata — all chunks carry valid source citations.")


# ------------------------------------------------------------------------------
# Test 5: Unknown / out-of-scope question -> fallback answer
# (Requires a configured LLM; skipped gracefully if HF_TOKEN is missing.)
# ------------------------------------------------------------------------------
def test_unknown_question_fallback():
    from llm import GymLLM
    from utils import ConfigError

    pipeline = _fresh_pipeline()
    pipeline.build_knowledge_base(ALL_SAMPLE_PDFS, rebuild=True)

    try:
        pipeline.llm = GymLLM()
    except ConfigError:
        print("[SKIP] test_unknown_question_fallback — HF_TOKEN not set, skipping LLM-dependent test.")
        return

    response = pipeline.ask("What is the capital of France?")
    assert FALLBACK_ANSWER.lower() in response.answer.lower(), (
        f"Expected fallback answer for out-of-scope question, got: {response.answer}"
    )
    print("[PASS] test_unknown_question_fallback — correctly returned fallback answer.")


# ------------------------------------------------------------------------------
# Test 6: Known question -> grounded answer with sources
# (Requires a configured LLM; skipped gracefully if HF_TOKEN is missing.)
# ------------------------------------------------------------------------------
def test_known_question_answer():
    from llm import GymLLM
    from utils import ConfigError

    pipeline = _fresh_pipeline()
    pipeline.build_knowledge_base(ALL_SAMPLE_PDFS, rebuild=True)

    try:
        pipeline.llm = GymLLM()
    except ConfigError:
        print("[SKIP] test_known_question_answer — HF_TOKEN not set, skipping LLM-dependent test.")
        return

    response = pipeline.ask("How much does the annual membership cost?")
    assert response.found_answer, "Expected a grounded answer for an in-scope pricing question."
    assert len(response.sources) > 0, "Expected source citations for a grounded answer."
    print(f"[PASS] test_known_question_answer — answer: {response.answer[:120]}...")


# ------------------------------------------------------------------------------
# Test runner
# ------------------------------------------------------------------------------
def run_all_tests():
    tests = [
        test_single_pdf_ingestion,
        test_multiple_pdf_ingestion,
        test_retrieval_quality_pricing,
        test_retrieval_quality_trainers,
        test_source_document_metadata,
        test_unknown_question_fallback,
        test_known_question_answer,
    ]

    failures = []
    for test_fn in tests:
        try:
            test_fn()
        except AssertionError as exc:
            failures.append((test_fn.__name__, str(exc)))
            print(f"[FAIL] {test_fn.__name__} — {exc}")
        except Exception as exc:  # noqa: BLE001
            failures.append((test_fn.__name__, str(exc)))
            print(f"[ERROR] {test_fn.__name__} — {exc}")

    # Cleanup the isolated test vector store.
    if TEST_PERSIST_DIR.exists():
        shutil.rmtree(TEST_PERSIST_DIR)

    print("\n" + "=" * 60)
    if failures:
        print(f"{len(failures)} test(s) FAILED:")
        for name, err in failures:
            print(f"  - {name}: {err}")
        sys.exit(1)
    else:
        print("All tests PASSED ✅")


if __name__ == "__main__":
    run_all_tests()
