"""
llm.py
======
Wraps calls to the Hugging Face Inference API (chat completion) so the rest
of the app can request an answer without worrying about HTTP details,
retries, or error handling.

Author: Gym RAG Chatbot Team
"""

from __future__ import annotations

from typing import List, Optional

from huggingface_hub import InferenceClient

from utils import get_env_var, get_logger, timed

logger = get_logger(__name__)


# The system prompt that constrains the LLM to only answer from context and
# forces the required fallback response when the answer isn't present.
SYSTEM_PROMPT = """You are an AI assistant for a gym business.
Answer only using the provided context.
If the answer is missing, respond:
'I don't know based on the provided documents.'
Never hallucinate."""


class LLMClientError(Exception):
    """Raised when the Hugging Face Inference API call fails."""
    pass


class GymLLM:
    """
    Object-oriented wrapper around the Hugging Face Inference API for
    generating grounded answers to gym-related questions.
    """

    def __init__(
        self,
        hf_token: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> None:
        self.hf_token = hf_token or get_env_var("HF_TOKEN", required=True)
        self.model_name = model_name or get_env_var(
            "HF_LLM_MODEL", default="meta-llama/Llama-3.1-8B-Instruct"
        )
        self.temperature = float(
            temperature if temperature is not None else get_env_var("LLM_TEMPERATURE", default=0.1)
        )
        self.max_new_tokens = int(
            max_new_tokens
            if max_new_tokens is not None
            else get_env_var("LLM_MAX_NEW_TOKENS", default=512)
        )

        self._client = InferenceClient(model=self.model_name, token=self.hf_token)
        logger.info("Initialized GymLLM with model '%s'", self.model_name)

    @timed
    def generate_answer(self, question: str, context: str) -> str:
        """
        Send the question + retrieved context to the LLM and return its
        grounded answer.

        Args:
            question: The user's question.
            context: Concatenated text of the top-k retrieved chunks.

        Returns:
            The model's answer as plain text.

        Raises:
            LLMClientError: If the Hugging Face API call fails.
        """
        user_prompt = self._build_user_prompt(question, context)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = self._client.chat_completion(
                messages=messages,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
            answer = response.choices[0].message.content
            return answer.strip() if answer else "I don't know based on the provided documents."

        except Exception as exc:  # noqa: BLE001
            logger.error("Hugging Face Inference API call failed: %s", exc)
            raise LLMClientError(
                f"Failed to get a response from the language model ('{self.model_name}'). "
                f"Details: {exc}"
            ) from exc

    @staticmethod
    def _build_user_prompt(question: str, context: str) -> str:
        """
        Construct the user-turn prompt combining retrieved context and the
        question, with explicit instructions reinforcing the system prompt.
        """
        if not context.strip():
            context = "(No relevant context was retrieved from the documents.)"

        return f"""Context from gym documents:
---------------------
{context}
---------------------

Question: {question}

Instructions:
- Use ONLY the context above to answer.
- If the context does not contain the answer, respond exactly:
  "I don't know based on the provided documents."
- Be concise, accurate, and helpful. Do not invent details.

Answer:"""


def build_context_string(chunks: List[str], max_chars: int = 6000) -> str:
    """
    Join retrieved chunks into a single context string for the LLM prompt,
    truncating if the combined length would be excessive.

    Args:
        chunks: List of chunk texts (already ordered by relevance).
        max_chars: Maximum total characters allowed in the context.

    Returns:
        A single string with chunks separated by blank lines.
    """
    joined = "\n\n".join(chunks)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "..."
    return joined
