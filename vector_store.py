"""
vector_store.py
----------------
Persistent ChromaDB vector store with sentence-transformers embeddings.
"""

from __future__ import annotations
from typing import List, Optional, Union

import chromadb
from sentence_transformers import SentenceTransformer

from config import settings
from ingestion import Chunk


class LocalEmbeddingFunction:
    """Custom embedding function wrapper for ChromaDB."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._embedder = SentenceTransformer(model_name)

    def __call__(self, input: List[str]) -> List[List[float]]:
        """Chroma may call this directly — must return list of vectors."""
        vectors = self._embedder.encode(input)
        return [vec.tolist() for vec in vectors]

    def embed_documents(self, input: List[str]) -> List[List[float]]:
        """Embed multiple documents."""
        vectors = self._embedder.encode(input)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, input: Union[str, List[str]]) -> List[float]:
        """Embed a single query string — must return one vector."""
        if isinstance(input, str):
            vec = self._embedder.encode([input])[0]   # 1D NumPy array
        elif isinstance(input, list) and len(input) > 0:
            vec = self._embedder.encode([input[0]])[0]
        else:
            raise TypeError(f"Unsupported input type for embed_query: {type(input)}")
        return vec.tolist()   # ensures a list of floats

    def name(self) -> str:
        return "sentence-transformers-all-MiniLM-L6-v2"


class VectorStore:
    """Persistent ChromaDB vector store with custom embeddings."""

    def __init__(self):
        self._client = chromadb.PersistentClient(path=settings.chroma_dir)
        self._embed_fn = LocalEmbeddingFunction()

        self._collection = self._client.get_or_create_collection(
            name=settings.collection_name,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Chunk]) -> int:
        if not chunks:
            return 0
        self._collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {"source": c.source, "chunk_index": c.chunk_index} for c in chunks
            ],
        )
        return len(chunks)

    def query(self, question: str, top_k: Optional[int] = None) -> List[dict]:
        """Return the most relevant chunks for a question."""
        top_k = top_k or settings.top_k
        count = self._collection.count()
        if count == 0:
            return []
        top_k = min(top_k, count)

        # ✅ Explicitly embed query and wrap in list of vectors
        query_vec = self._embed_fn.embed_query(question)
        results = self._collection.query(
            query_embeddings=[query_vec],   # <-- FIX: wrap in extra list
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            similarity = 1 - dist
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "chunk_index": meta.get("chunk_index", -1),
                    "similarity": round(float(similarity), 4),
                }
            )
        return hits

    def list_sources(self) -> List[str]:
        data = self._collection.get(include=["metadatas"])
        sources = {m.get("source", "unknown") for m in data.get("metadatas", [])}
        return sorted(sources)

    def document_count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        self._client.delete_collection(settings.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=settings.collection_name,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
