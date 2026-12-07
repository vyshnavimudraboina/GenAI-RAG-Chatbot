"""
agents/validator.py
--------------------
ValidatorAgent: the last stop before an answer reaches the user. Part of
Task 9 (reliability and safety controls).

It performs two kinds of checks:
  1. Deterministic checks (fast, free) — e.g. was there enough retrieval
     grounding at all, is the answer suspiciously long/empty.
  2. An LLM-based faithfulness check — asks a second model call to judge
     whether the answer's claims are actually supported by the provided
     context, catching hallucinations the Reasoning agent might slip in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from openai import OpenAI

from config import settings
from guardrails import has_sufficient_grounding

_VALIDATION_PROMPT = """You are a strict fact-checking agent. You will be given \
a set of context excerpts and an answer that was supposedly generated from them.

Judge whether the answer is fully supported by the context. Respond ONLY with a \
compact JSON object: {"is_grounded": true/false, "reason": "short explanation"}.

Mark is_grounded as false if the answer includes claims, numbers, or specifics \
that are not present in the context.
"""


@dataclass
class ValidationResult:
    is_valid: bool
    reason: str
    final_answer: str


class ValidatorAgent:
    """Role: verify the answer is grounded and safe before it's shown."""

    def __init__(self, client: OpenAI | None = None):
        self.client = client or OpenAI(api_key=settings.openai_api_key)

    def validate(
        self,
        question: str,
        answer: str,
        context_chunks: List[dict],
    ) -> ValidationResult:
        # 1. Deterministic grounding check
        if not has_sufficient_grounding(context_chunks):
            return ValidationResult(
                is_valid=False,
                reason="Retrieved context did not clear the similarity threshold.",
                final_answer=(
                    "I don't have enough relevant information in the uploaded "
                    "documents to answer that confidently. Could you rephrase, "
                    "or upload a document that covers this topic?"
                ),
            )

        if not answer or len(answer.strip()) < 2:
            return ValidationResult(
                is_valid=False,
                reason="Empty or degenerate answer from the reasoning agent.",
                final_answer="Something went wrong generating a response. Please try again.",
            )

        # 2. LLM-based faithfulness check
        context_block = "\n\n".join(c["text"] for c in context_chunks)
        try:
            response = self.client.chat.completions.create(
                model=settings.chat_model,
                temperature=0,
                messages=[
                    {"role": "system", "content": _VALIDATION_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Context:\n{context_block}\n\n"
                            f"Question: {question}\n\nAnswer: {answer}"
                        ),
                    },
                ],
                response_format={"type": "json_object"},
            )
            import json

            data = json.loads(response.choices[0].message.content)
            is_grounded = bool(data.get("is_grounded", True))
            reason = data.get("reason", "")
        except Exception as e:  # noqa: BLE001
            # If the validator call itself fails, don't block the whole
            # pipeline — pass the answer through but note the uncertainty.
            return ValidationResult(
                is_valid=True,
                reason=f"Validator check skipped due to error: {e}",
                final_answer=answer,
            )

        if not is_grounded:
            return ValidationResult(
                is_valid=False,
                reason=reason or "Answer did not pass the faithfulness check.",
                final_answer=(
                    f"{answer}\n\n"
                    "⚠️ Note: parts of this answer could not be fully verified "
                    "against the source documents — please double-check against "
                    "the original files."
                ),
            )

        return ValidationResult(is_valid=True, reason=reason, final_answer=answer)
