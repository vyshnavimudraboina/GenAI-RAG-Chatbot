"""
config.py
---------
Central configuration for the Generative AI + Agentic RAG capstone project.
All tunable settings live here so the rest of the codebase never hardcodes
values inline. Settings are read from environment variables (via a .env
file) with sensible defaults.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load variables from a local .env file if present (never commit this file)
load_dotenv()


@dataclass(frozen=True)
class Settings:
    # --- LLM / Embeddings provider ---
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # --- Chunking ---
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))       # characters per chunk
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))  # overlap between chunks

    # --- Retrieval ---
    top_k: int = int(os.getenv("TOP_K", "5"))                    # chunks retrieved per query
    similarity_threshold: float = float(os.getenv("SIM_THRESHOLD", "0.15"))

    # --- Storage paths ---
    upload_dir: str = os.getenv("UPLOAD_DIR", "data/uploads")
    chroma_dir: str = os.getenv("CHROMA_DIR", "data/chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "enterprise_docs")

    # --- Guardrails ---
    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "25"))
    allowed_extensions: tuple = (".pdf", ".txt", ".csv", ".xlsx", ".xls")
    max_question_length: int = int(os.getenv("MAX_QUESTION_LENGTH", "500"))

    # --- Agent behavior ---
    max_agent_retries: int = int(os.getenv("MAX_AGENT_RETRIES", "2"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))


settings = Settings()
