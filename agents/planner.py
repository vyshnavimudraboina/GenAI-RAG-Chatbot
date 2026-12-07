"""
agents/planner.py
------------------
PlannerAgent: the first stop in the pipeline.

Its job is to look at the user's raw question and decide *how* to answer
it — e.g. whether it needs document retrieval at all, whether it should
be split into sub-questions, and what search query to actually send to
the vector store. Keeping this as its own agent (rather than baking it
into the retriever) is what makes the system "agentic" rather than a
plain RAG pipeline: the plan is an explicit, inspectable artifact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List

from openai import OpenAI

from config import settings

_SYSTEM_PROMPT = """You are the Planning agent in a multi-agent RAG system.
Given a user's question about a set of uploaded enterprise documents, decide:
1. search_queries: one to three focused search queries to run against the
   document vector store (rephrase the question if that helps retrieval;
   for a broad question, break it into narrower sub-queries).
2. needs_retrieval: true unless the question is pure chit-chat / greeting
   that has nothing to do with any document.

Respond ONLY with a compact JSON object, no prose, in this exact shape:
{"needs_retrieval": true, "search_queries": ["...", "..."]}
"""


@dataclass
class Plan:
    needs_retrieval: bool
    search_queries: List[str] = field(default_factory=list)


class PlannerAgent:
    """Role: turn a raw user question into a concrete retrieval plan."""

    def __init__(self, client: OpenAI | None = None):
        self.client = client or OpenAI(api_key=settings.openai_api_key)

    def plan(self, question: str) -> Plan:
        try:
            response = self.client.chat.completions.create(
                model=settings.chat_model,
                temperature=0,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                response_format={"type": "json_object"},
            )
            data = json.loads(response.choices[0].message.content)
            queries = data.get("search_queries") or [question]
            return Plan(
                needs_retrieval=bool(data.get("needs_retrieval", True)),
                search_queries=queries[:3],
            )
        except Exception:
            # Fail safe: if planning breaks for any reason, fall back to a
            # single direct search on the original question rather than
            # blocking the whole pipeline.
            return Plan(needs_retrieval=True, search_queries=[question])
