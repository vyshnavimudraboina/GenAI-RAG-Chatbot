"""
agents/reasoner.py
-------------------
ReasoningAgent: Task 7 (Retrieval-Augmented Generation pipeline) lives
here. Combines the retrieved chunks with the user's question and asks
the LLM to produce a grounded answer, explicitly instructed to say when
it doesn't know rather than fabricate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import os

from openai import OpenAI
from config import settings

_SYSTEM_PROMPT = """You are the Reasoning agent in a multi-agent RAG system \
that answers questions about a user's uploaded enterprise documents.

Rules:
- Answer ONLY using the provided context excerpts. Do not use outside knowledge.
- If the context does not contain the answer, say clearly that the documents \
don't contain enough information to answer, rather than guessing.
- Cite which source file(s) you used, e.g. "(source: report.pdf)".
- Be concise and directly answer the question first, then add supporting detail.
"""


@dataclass
class ReasonedAnswer:
    answer: str
    used_sources: List[str]


class ReasoningAgent:
    """Role: generate a grounded answer from retrieved context."""

    def __init__(self, client: OpenAI | None = None):
        # Use Groq client instead of OpenAI
        self.client = client or OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")
        )

    def answer(self, question: str, context_chunks: List[dict]) -> ReasonedAnswer:
        if not context_chunks:
            return ReasonedAnswer(
                answer=(
                    "I couldn't find relevant information in the uploaded "
                    "documents to answer that question."
                ),
                used_sources=[],
            )

        context_block = "\n\n".join(
            f"[{i + 1}] (source: {c['source']}, chunk {c['chunk_index']}, "
            f"similarity {c['similarity']})\n{c['text']}"
            for i, c in enumerate(context_chunks)
        )

        user_prompt = (
            f"Context excerpts:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the context above."
        )

        response = self.client.chat.completions.create(
            model=settings.chat_model,  # e.g. "llama-3.3-70b-versatile"
            temperature=settings.llm_temperature,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        answer_text = response.choices[0].message.content.strip()
        sources = sorted({c["source"] for c in context_chunks})
        return ReasonedAnswer(answer=answer_text, used_sources=sources)
