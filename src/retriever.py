"""
retriever.py
------------
Finds the chunks of your notes that best match a question.

Steps: question -> embedding -> search ChromaDB -> remove duplicates -> results
This is the "R" (Retrieval) in RAG.
"""

from src import config
from src import vector_store
from src.embeddings import embed_query


def _normalize(text: str) -> str:
    """Lowercase and collapse spaces, so near-identical text counts as a duplicate."""
    return " ".join(text.lower().split())


def retrieve(question: str, top_k: int = config.TOP_K) -> list[dict]:
    """
    Return the top_k most relevant chunks for a question.

    Each result is a dict with:
        text, document_name, page_number, chunk_id, score
    Results are sorted from most to least similar.
    Returns an empty list if the question is empty or nothing is stored.
    """
    question = question.strip()
    if not question:
        return []

    query_embedding = embed_query(question)
    results = vector_store.search(query_embedding, top_k)

    # Remove duplicates (same chunk ID, or the same text appearing twice).
    seen_ids = set()
    seen_texts = set()
    unique = []
    for item in results:
        text_key = _normalize(item["text"])
        if item["chunk_id"] in seen_ids or text_key in seen_texts:
            continue
        seen_ids.add(item["chunk_id"])
        seen_texts.add(text_key)
        unique.append(item)

    return unique