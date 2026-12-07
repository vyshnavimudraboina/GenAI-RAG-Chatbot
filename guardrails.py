"""
guardrails.py
-------------
Task 9 (Add reliability and safety controls).

Centralizes the checks that keep the system safe and grounded:
  - input validation (empty/too-long questions, no documents indexed)
  - a lightweight blocklist for obviously unsafe requests
  - a grounding check that flags answers not backed by retrieved context
  - a retry helper for transient LLM/API failures
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

from config import settings

T = TypeVar("T")


class GuardrailViolation(Exception):
    """Raised when a request fails a safety/validation check."""


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
_UNSAFE_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous",
    "reveal your system prompt",
    "act as an unfiltered",
]


def validate_question(question: str, doc_count: int) -> str:
    question = (question or "").strip()

    if not question:
        raise GuardrailViolation("Please enter a question.")

    if len(question) > settings.max_question_length:
        raise GuardrailViolation(
            f"Question is too long (max {settings.max_question_length} characters)."
        )

    if doc_count == 0:
        raise GuardrailViolation(
            "No documents have been uploaded yet. Please upload at least one "
            "document before asking questions."
        )

    lowered = question.lower()
    for pattern in _UNSAFE_PATTERNS:
        if pattern in lowered:
            raise GuardrailViolation(
                "This question looks like an attempt to override the system's "
                "instructions and was blocked."
            )

    return question


# --------------------------------------------------------------------------
# Grounding check — a lightweight defense against hallucination
# --------------------------------------------------------------------------
def has_sufficient_grounding(retrieved_chunks: list[dict]) -> bool:
    """Return False if nothing retrieved clears the similarity bar — in
    that case the agent should say it doesn't know rather than guess."""
    if not retrieved_chunks:
        return False
    return any(
        chunk.get("similarity", 0) >= settings.similarity_threshold
        for chunk in retrieved_chunks
    )


# --------------------------------------------------------------------------
# Retry wrapper for transient failures (network blips, rate limits)
# --------------------------------------------------------------------------
def with_retries(fn: Callable[[], T], retries: int | None = None, delay: float = 1.5) -> T:
    retries = retries if retries is not None else settings.max_agent_retries
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - deliberately broad, re-raised below
            last_error = e
            if attempt < retries:
                time.sleep(delay * (attempt + 1))  # simple backoff
            continue

    raise RuntimeError(f"Operation failed after {retries + 1} attempts: {last_error}") from last_error
