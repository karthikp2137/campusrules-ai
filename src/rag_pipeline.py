"""
rag_pipeline.py
---------------
Connects all the pieces into two simple actions for the app:

  1. process_uploaded_files(...)  PDF -> text -> chunks -> embeddings -> ChromaDB
  2. ask(...)                     question -> retrieve chunks -> Gemini -> answer

The Streamlit interface only needs to call these functions.
"""

from src import config
from src import vector_store
from src.chunker import chunk_pages
from src.context import add_neighbour_text
from src.embeddings import embed_chunks
from src.llm import NOT_FOUND_MESSAGE, generate_answer
from src.pdf_processor import PDFProcessingError, extract_pages_from_bytes
from src.retriever import retrieve


def process_pdf_bytes(pdf_bytes: bytes, document_name: str) -> dict:
    """Process ONE PDF (given as bytes) and store it in the database."""
    # Path(...).name keeps only the file name, never a folder path (safer)
    safe_name = config.Path(document_name).name

    pages = extract_pages_from_bytes(pdf_bytes, safe_name)   # may raise PDFProcessingError
    chunks = chunk_pages(pages)
    saved = vector_store.add_chunks(embed_chunks(chunks))

    # Keep a copy of the PDF on disk
    (config.UPLOAD_DIR / safe_name).write_bytes(pdf_bytes)

    return {"document_name": safe_name, "pages": len(pages), "chunks": saved}


def process_uploaded_files(uploaded_files) -> dict:
    """
    Process every PDF uploaded in Streamlit.
    One bad PDF does not stop the others.

    Returns: {"processed": [ {document_name, pages, chunks}, ... ],
              "errors":    [ "message", ... ]}
    """
    processed = []
    errors = []

    for uploaded in uploaded_files:
        try:
            processed.append(process_pdf_bytes(uploaded.getvalue(), uploaded.name))
        except PDFProcessingError as error:
            errors.append(str(error))
        except Exception as error:
            errors.append(f"Could not process '{uploaded.name}': {error}")

    return {"processed": processed, "errors": errors}


def ask(
    question: str,
    top_k: int = config.TOP_K,
    temperature: float = config.LLM_TEMPERATURE,
) -> dict:
    """
    Answer a question using only the stored documents.

    Returns a dict:
        answer           - the answer text
        sources          - [{"document_name", "page_number"}, ...]
        retrieved_chunks - the passages the search found (Gemini also gets a
                           little neighbouring text, see context.py)
        found            - True if a real answer was found
        error            - an error message, or None
    """
    question = question.strip()

    def reply(answer="", sources=None, chunks=None, found=False, error=None):
        return {
            "answer": answer,
            "sources": sources or [],
            "retrieved_chunks": chunks or [],
            "found": found,
            "error": error,
        }

    if not question:
        return reply(error="Please type a question.")

    if vector_store.count_chunks() == 0:
        return reply(error="No documents yet. Upload PDFs and click 'Process PDFs' first.")

    try:
        chunks = retrieve(question, top_k)
        passages = add_neighbour_text(chunks)
    except Exception as error:
        return reply(error=f"Search failed: {error}")

    result = generate_answer(question, passages, temperature)

    if result["error"]:
        return reply(error=result["error"], chunks=chunks)

    found = result["answer"] != NOT_FOUND_MESSAGE
    return reply(
        answer=result["answer"],
        sources=result["sources"],
        chunks=chunks if found else [],   # show passages only when an answer was found
        found=found,
    )


def clear_database() -> None:
    """Empty ChromaDB and delete the saved PDF copies."""
    vector_store.clear_database()
    for pdf_file in config.UPLOAD_DIR.glob("*.pdf"):
        pdf_file.unlink()