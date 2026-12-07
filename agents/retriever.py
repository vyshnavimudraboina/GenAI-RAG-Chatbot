"""
agents/retriever.py
--------------------
RetrieverAgent: executes the Planner's search queries against the vector
store, merges and de-duplicates the results, and hands back a ranked
context set for the Reasoning agent.
"""

from __future__ import annotations

from typing import List

from vector_store import VectorStore


class RetrieverAgent:
    """Role: fetch the most relevant document chunks for a plan."""

    def __init__(self, store: VectorStore):
        self.store = store

    def retrieve(self, search_queries: List[str], top_k: int | None = None) -> List[dict]:
        seen_texts = set()
        merged: List[dict] = []

        for query in search_queries:
            hits = self.store.query(query, top_k=top_k)
            for hit in hits:
                key = (hit["source"], hit["chunk_index"])
                if key in seen_texts:
                    continue
                seen_texts.add(key)
                merged.append(hit)

        merged.sort(key=lambda h: h["similarity"], reverse=True)
        return merged
