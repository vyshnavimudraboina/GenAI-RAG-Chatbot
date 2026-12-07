"""
orchestrator.py
----------------
Task 8 (Implement agent-based reasoning) — this module is the "agentic"
core of the application. It wires the four agents together into a single
pipeline and is the one place that defines the workflow:

    User question
        -> PlannerAgent      (decide what to search for)
        -> RetrieverAgent    (fetch relevant chunks)
        -> ReasoningAgent    (generate a grounded answer)
        -> ValidatorAgent    (fact-check before returning)

Each stage's output is captured in an AgentTrace so the UI (and the
documentation) can show exactly what each agent did — this transparency
is what turns a plain RAG call into an inspectable agentic workflow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import os

from openai import OpenAI

from agents import PlannerAgent, RetrieverAgent, ReasoningAgent, ValidatorAgent
from guardrails import GuardrailViolation, validate_question, with_retries
from vector_store import VectorStore


@dataclass
class AgentTrace:
    """A transparent record of what each agent did for one query —
    useful for debugging and for the documentation deliverable."""
    plan_queries: List[str] = field(default_factory=list)
    needs_retrieval: bool = True
    retrieved_chunks: List[dict] = field(default_factory=list)
    raw_answer: str = ""
    used_sources: List[str] = field(default_factory=list)
    is_valid: bool = True
    validation_reason: str = ""
    final_answer: str = ""
    error: str | None = None


class AgentOrchestrator:
    def __init__(self, store: VectorStore):
        # ✅ Use Groq API key and base URL instead of OpenAI defaults
        client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")
        )
        self.planner = PlannerAgent(client)
        self.retriever = RetrieverAgent(store)
        self.reasoner = ReasoningAgent(client)
        self.validator = ValidatorAgent(client)
        self.store = store

    def run(self, question: str) -> AgentTrace:
        trace = AgentTrace()

        # --- Guardrails: validate input before spending any tokens ---
        try:
            question = validate_question(question, self.store.document_count())
        except GuardrailViolation as e:
            trace.error = str(e)
            trace.final_answer = str(e)
            trace.is_valid = False
            return trace

        try:
            # --- 1. Plan ---
            plan = with_retries(lambda: self.planner.plan(question))
            trace.plan_queries = plan.search_queries
            trace.needs_retrieval = plan.needs_retrieval

            if not plan.needs_retrieval:
                trace.final_answer = (
                    "Hi! I'm here to answer questions about the documents "
                    "you've uploaded. Ask me anything about their content."
                )
                return trace

            # --- 2. Retrieve ---
            chunks = with_retries(lambda: self.retriever.retrieve(plan.search_queries))
            trace.retrieved_chunks = chunks

            # --- 3. Reason ---
            reasoned = with_retries(lambda: self.reasoner.answer(question, chunks))
            trace.raw_answer = reasoned.answer
            trace.used_sources = reasoned.used_sources

            # --- 4. Validate ---
            result = with_retries(
                lambda: self.validator.validate(question, reasoned.answer, chunks)
            )
            trace.is_valid = result.is_valid
            trace.validation_reason = result.reason
            trace.final_answer = result.final_answer

        except Exception as e:  # noqa: BLE001 - top-level safety net (Task 9)
            trace.error = str(e)
            trace.final_answer = (
                "Sorry, something went wrong while processing your question. "
                "Please try again in a moment."
            )
            trace.is_valid = False

        return trace
