"""
vector_store.py
---------------
Stores chunk embeddings in ChromaDB and searches them by meaning.

ChromaDB saves its data in data/chroma_db/, so it survives app restarts.
"""

import chromadb
from chromadb.config import Settings

from src import config

_client = None


def get_client():
    """Open the saved database (created on first use)."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def get_collection():
    """
    Get our collection (like a table). It is created if it does not exist.
    We ask Chroma to compare embeddings using cosine similarity.
    """
    client = get_client()
    try:
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
        )
    except Exception:
        # Fallback for other Chroma versions
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )


def add_chunks(embedded_chunks: list[dict]) -> int:
    """
    Save chunks (each with an "embedding") into the database.
    "upsert" means: add it, or update it if that ID already exists.
    So processing the same PDF twice does not create duplicates.
    Returns the number of chunks saved.
    """
    if not embedded_chunks:
        return 0

    collection = get_collection()
    batch_size = 500  # save in batches to stay within Chroma's limits

    for start in range(0, len(embedded_chunks), batch_size):
        batch = embedded_chunks[start:start + batch_size]
        collection.upsert(
            ids=[c["chunk_id"] for c in batch],
            embeddings=[c["embedding"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "document_name": c["document_name"],
                    "page_number": c["page_number"],
                    "chunk_id": c["chunk_id"],
                }
                for c in batch
            ],
        )
    return len(embedded_chunks)


def search(query_embedding: list[float], top_k: int = config.TOP_K) -> list[dict]:
    """
    Find the top_k chunks whose meaning is closest to the question.
    Returns a list of dicts: text, document_name, page_number, chunk_id, score.
    """
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    found = []
    for text, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        found.append(
            {
                "text": text,
                "document_name": meta["document_name"],
                "page_number": meta["page_number"],
                "chunk_id": meta["chunk_id"],
                "score": round(1 - distance, 4),  # cosine distance -> similarity
            }
        )
    return found


def get_chunks(chunk_ids: list[str]) -> dict[str, dict]:
    """Look up chunks by ID. IDs that do not exist are simply left out."""
    if not chunk_ids:
        return {}
    data = get_collection().get(ids=chunk_ids, include=["documents", "metadatas"])
    return {
        chunk_id: {
            "text": text,
            "document_name": meta["document_name"],
            "page_number": meta["page_number"],
        }
        for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
    }


def count_chunks() -> int:
    """How many chunks are stored right now."""
    return get_collection().count()


def list_documents() -> list[str]:
    """Names of all PDFs that have chunks in the database."""
    data = get_collection().get(include=["metadatas"])
    return sorted({meta["document_name"] for meta in data["metadatas"]})


def clear_database() -> None:
    """Delete everything stored in the collection."""
    client = get_client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass  # nothing to delete
    get_collection()  # create a fresh, empty collection