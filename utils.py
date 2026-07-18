"""
utils.py
========
Shared utility functions used across the Gym Business RAG Chatbot project.

Includes:
    - Logging setup
    - Environment variable loading / validation
    - File / path helpers
    - Text cleaning helpers
    - Simple timing decorator

Author: Gym RAG Chatbot Team
"""

from __future__ import annotations

import logging
import os
import time
import functools
from pathlib import Path
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv

# ------------------------------------------------------------------------------
# Logging configuration
# ------------------------------------------------------------------------------

def get_logger(name: str = "gym_rag_chatbot") -> logging.Logger:
    """
    Create (or fetch) a configured logger instance.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        A configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    return logger


logger = get_logger(__name__)


# ------------------------------------------------------------------------------
# Environment variable handling
# ------------------------------------------------------------------------------

class ConfigError(Exception):
    """Raised when required configuration/environment variables are missing."""
    pass


def load_environment(env_path: str | None = None) -> None:
    """
    Load environment variables from a .env file, if present.

    Args:
        env_path: Optional explicit path to a .env file. If None, python-dotenv
                   will search upward from the current working directory.
    """
    if env_path:
        loaded = load_dotenv(dotenv_path=env_path, override=False)
    else:
        loaded = load_dotenv(override=False)

    if loaded:
        logger.info("Environment variables loaded from .env file.")
    else:
        logger.warning(
            "No .env file found or loaded. Relying on system environment "
            "variables (this is normal in some deployments, e.g. Streamlit "
            "Cloud secrets or Colab environment variables)."
        )


def get_env_var(name: str, default: Any = None, required: bool = False) -> Any:
    """
    Fetch an environment variable with optional default and required-check.

    Args:
        name: Name of the environment variable.
        default: Value to return if the variable is not set.
        required: If True, raises ConfigError when the variable is missing.

    Returns:
        The environment variable's value (str) or the provided default.

    Raises:
        ConfigError: If required=True and the variable is not set.
    """
    value = os.getenv(name, default)
    if required and (value is None or value == ""):
        raise ConfigError(
            f"Required environment variable '{name}' is not set. "
            f"Please add it to your .env file (see .env.example)."
        )
    return value


# ------------------------------------------------------------------------------
# File / path helpers
# ------------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    """
    Ensure a directory exists, creating it (and parents) if necessary.

    Args:
        path: Directory path.

    Returns:
        The Path object for the ensured directory.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_pdf_files(directory: str | Path) -> list[Path]:
    """
    List all PDF files in a given directory (non-recursive).

    Args:
        directory: Directory to search.

    Returns:
        Sorted list of Path objects pointing to .pdf files.
    """
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(directory.glob("*.pdf"))


# ------------------------------------------------------------------------------
# Text cleaning helpers
# ------------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Normalize whitespace and strip stray control characters from extracted
    PDF text so that chunking and embeddings behave consistently.

    Args:
        text: Raw text extracted from a PDF page.

    Returns:
        Cleaned text.
    """
    if not text:
        return ""

    # Collapse multiple whitespace/newlines into single spaces, but keep
    # paragraph breaks readable.
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    cleaned = "\n".join(lines)

    # Remove null bytes / weird control chars that sometimes leak from PDFs.
    cleaned = cleaned.replace("\x00", "")

    return cleaned.strip()


def truncate_text(text: str, max_chars: int = 300) -> str:
    """
    Truncate text to a maximum number of characters, adding an ellipsis.

    Args:
        text: Text to truncate.
        max_chars: Maximum number of characters to keep.

    Returns:
        Truncated text (with "..." appended if truncated).
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


# ------------------------------------------------------------------------------
# Misc decorators
# ------------------------------------------------------------------------------

F = TypeVar("F", bound=Callable[..., Any])


def timed(func: F) -> F:
    """
    Decorator that logs how long a function took to execute.
    Useful for profiling embedding generation, retrieval, and LLM calls.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("%s completed in %.2fs", func.__name__, elapsed)
        return result

    return wrapper  # type: ignore[return-value]
