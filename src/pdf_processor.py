"""
pdf_processor.py
----------------
Reads PDF files and extracts text page by page.

Each page becomes one "page record":
    {"document_name": "DBMS_Unit_3.pdf", "page_number": 12, "text": "..."}
Keeping the file name and page number is what lets us show citations later.
"""

import re
from pathlib import Path

import pymupdf  # PyMuPDF library (also known as "fitz")


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or has no extractable text."""


def clean_text(text: str) -> str:
    """Tidy up messy whitespace from PDF extraction."""
    text = text.replace("\x00", "")            # remove null characters
    text = re.sub(r"[ \t]+", " ", text)         # many spaces/tabs -> one space
    text = re.sub(r" ?\n ?", "\n", text)        # remove spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)      # many blank lines -> one blank line
    return text.strip()


def extract_pages_from_bytes(pdf_bytes: bytes, document_name: str) -> list[dict]:
    """
    Extract text from PDF data held in memory.
    Returns a list of page records (empty pages are skipped).
    """
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as error:
        raise PDFProcessingError(
            f"Could not open '{document_name}'. The file may be damaged or not a real PDF."
        ) from error

    with doc:
        if doc.needs_pass:
            raise PDFProcessingError(
                f"'{document_name}' is password-protected. Please upload an unlocked copy."
            )

        pages = []
        for index, page in enumerate(doc):
            text = clean_text(page.get_text())
            if not text:
                continue  # skip empty pages (blank pages, or pages that are only images)
            pages.append(
                {
                    "document_name": document_name,
                    "page_number": index + 1,  # humans count pages from 1, Python from 0
                    "text": text,
                }
            )

    if not pages:
        raise PDFProcessingError(
            f"No readable text found in '{document_name}'. "
            "It may be a scanned PDF (pictures of pages). Try a PDF with selectable text."
        )

    return pages


def extract_pages_from_path(pdf_path) -> list[dict]:
    """Extract text from a PDF file on disk (used for testing)."""
    path = Path(pdf_path)
    if not path.exists():
        raise PDFProcessingError(f"File not found: {path}")
    return extract_pages_from_bytes(path.read_bytes(), path.name)


def extract_pages(uploaded_file) -> list[dict]:
    """
    Extract text from a file uploaded through Streamlit.
    Streamlit's uploaded file has a .name and a .getvalue() method.
    """
    return extract_pages_from_bytes(uploaded_file.getvalue(), uploaded_file.name)