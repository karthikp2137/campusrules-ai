"""
chunker.py
----------
Splits page text into small overlapping chunks.

Why? Searching small pieces finds the exact passage that answers a question.
Overlap keeps a sentence from being lost when it falls on the edge of a chunk.
Every chunk keeps its document name and page number for citations.
"""

import re
from pathlib import Path

from src import config


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Cut one long string into pieces of about `chunk_size` characters.
    Each piece starts `overlap` characters before the previous one ended.
    We try to cut at a paragraph end, sentence end or space, not mid-word.
    """
    chunks = []
    start = 0
    total = len(text)

    while start < total:
        end = min(start + chunk_size, total)

        # If this is not the last piece, look for a natural place to cut.
        # We only search the second half of the window so chunks stay large.
        if end < total:
            search_from = start + chunk_size // 2
            for separator in ["\n\n", ". ", "\n", " "]:
                position = text.rfind(separator, search_from, end)
                if position != -1:
                    end = position + len(separator)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break  # we reached the end of the text

        # Next chunk starts a little BEFORE this one ended (the overlap).
        # max(...) guarantees we always move forward, so no infinite loop.
        start = max(end - overlap, start + 1)

    return chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """
    Turn page records into chunk records.

    Input page:  {"document_name": ..., "page_number": ..., "text": ...}
    Output chunk: {"chunk_id": ..., "document_name": ..., "page_number": ..., "text": ...}
    """
    all_chunks = []

    for page in pages:
        # Make a safe ID from the file name (letters, digits, _ and - only)
        base_name = re.sub(r"[^A-Za-z0-9_-]", "_", Path(page["document_name"]).stem)

        pieces = split_text(page["text"], chunk_size, overlap)
        for number, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "chunk_id": f"{base_name}_{page['page_number']}_{number}",
                    "document_name": page["document_name"],
                    "page_number": page["page_number"],
                    "text": piece,
                }
            )

    return all_chunks