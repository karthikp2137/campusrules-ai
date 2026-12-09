"""
embeddings.py
-------------
Turns text into embeddings (lists of numbers that capture meaning).

We use the SentenceTransformers model "all-MiniLM-L6-v2".
It runs on your own computer, so it is free and needs no API key.
"""

from sentence_transformers import SentenceTransformer

from src import config

# The model is loaded only once (loading takes a few seconds).
_model = None


def get_model() -> SentenceTransformer:
    """Load the embedding model the first time, then reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert a list of texts into a list of embeddings."""
    model = get_model()
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,   # makes similarity scores easier to compare
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Add an "embedding" to every chunk.
    The chunk keeps its chunk_id, document_name, page_number and text.
    """
    if not chunks:
        return []

    vectors = embed_texts([chunk["text"] for chunk in chunks])

    embedded = []
    for chunk, vector in zip(chunks, vectors):
        item = dict(chunk)        # copy, so the original chunk is not changed
        item["embedding"] = vector
        embedded.append(item)
    return embedded


def embed_query(question: str) -> list[float]:
    """Convert one user question into an embedding."""
    return embed_texts([question])[0]