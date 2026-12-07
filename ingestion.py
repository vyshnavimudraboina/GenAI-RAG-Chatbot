"""
ingestion.py
------------
Task 3 (Implement document ingestion) + Task 4 (Prepare data for semantic search).

Responsibilities:
  1. Load raw text out of PDF / TXT / CSV / Excel files.
  2. Clean and normalize that text.
  3. Split it into overlapping chunks sized for embedding + retrieval.

Each function raises a clear, user-facing exception on bad input so the
calling layer (Streamlit app) can show a friendly error instead of a
stack trace — this is part of Task 9 (reliability & safety controls).
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from typing import List

import pandas as pd
from pypdf import PdfReader

from config import settings


class IngestionError(Exception):
    """Raised when a document cannot be read or processed."""


@dataclass
class Chunk:
    """A single unit of retrievable text."""
    id: str
    text: str
    source: str          # original filename
    chunk_index: int
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# File validation (guardrail — Task 9)
# --------------------------------------------------------------------------
def validate_file(file_path: str, file_size_bytes: int) -> None:
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in settings.allowed_extensions:
        raise IngestionError(
            f"Unsupported file type '{ext}'. Allowed types: "
            f"{', '.join(settings.allowed_extensions)}"
        )
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        raise IngestionError(
            f"File exceeds the {settings.max_file_size_mb}MB size limit."
        )


# --------------------------------------------------------------------------
# Per-format extraction
# --------------------------------------------------------------------------
def _extract_pdf(path: str) -> str:
    try:
        reader = PdfReader(path)
    except Exception as e:
        raise IngestionError(f"Could not open PDF: {e}") from e

    pages_text = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages_text.append(f"[Page {i + 1}]\n{text}")
    if not pages_text:
        raise IngestionError(
            "No extractable text found in this PDF (it may be a scanned "
            "image without OCR)."
        )
    return "\n\n".join(pages_text)


def _extract_txt(path: str) -> str:
    for encoding in ("utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise IngestionError("Could not decode text file with utf-8 or latin-1.")


def _extract_csv(path: str) -> str:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise IngestionError(f"Could not parse CSV: {e}") from e
    return _dataframe_to_text(df)


def _extract_excel(path: str) -> str:
    try:
        sheets = pd.read_excel(path, sheet_name=None)
    except Exception as e:
        raise IngestionError(f"Could not parse Excel file: {e}") from e

    parts = []
    for sheet_name, df in sheets.items():
        parts.append(f"[Sheet: {sheet_name}]\n{_dataframe_to_text(df)}")
    return "\n\n".join(parts)


def _dataframe_to_text(df: pd.DataFrame) -> str:
    """Render a dataframe as row-wise natural-language-ish text, which
    embeds and retrieves far better than a raw CSV dump."""
    if df.empty:
        return ""
    lines = []
    columns = list(df.columns)
    for _, row in df.iterrows():
        pieces = [f"{col}: {row[col]}" for col in columns]
        lines.append(" | ".join(pieces))
    return "\n".join(lines)


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".txt": _extract_txt,
    ".csv": _extract_csv,
    ".xlsx": _extract_excel,
    ".xls": _extract_excel,
}


def extract_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise IngestionError(f"No extractor registered for '{ext}'.")
    return extractor(path)


# --------------------------------------------------------------------------
# Cleaning + chunking (Task 4)
# --------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    source: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Chunk]:
    """Simple sliding-window chunker with sentence-boundary snapping so
    chunks don't cut mid-sentence when possible."""
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    text = clean_text(text)
    if not text:
        return []

    chunks: List[Chunk] = []
    start = 0
    idx = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)

        # try to snap to the nearest sentence end within the chunk
        if end < n:
            window = text[start:end]
            last_period = max(window.rfind(". "), window.rfind(".\n"))
            if last_period > chunk_size * 0.5:  # only snap if it's not too early
                end = start + last_period + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    text=piece,
                    source=source,
                    chunk_index=idx,
                )
            )
            idx += 1

        if end >= n:
            break
        start = max(end - chunk_overlap, start + 1)  # guarantee forward progress

    return chunks


def process_file(path: str, original_filename: str) -> List[Chunk]:
    """Full ingestion pipeline for one file: extract -> clean -> chunk."""
    raw_text = extract_text(path)
    return chunk_text(raw_text, source=original_filename)
