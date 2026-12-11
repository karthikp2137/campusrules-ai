"""
config.py
---------
All settings for CampusRules AI live here.
Change a value here and the whole app uses the new value.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Reads the .env file and loads its values as environment variables.
# If there is no .env file (e.g. on Streamlit Cloud), this does nothing.
load_dotenv()

# ---------- Folder paths ----------
# BASE_DIR = the main project folder (campusrules-ai/)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploaded_pdfs"   # where uploaded PDFs are saved
CHROMA_DIR = DATA_DIR / "chroma_db"       # where the vector database lives
EVALUATION_DIR = BASE_DIR / "evaluation"

# Make sure the folders exist (does nothing if they already do)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Chunking settings ----------
# A "chunk" is a small piece of text cut from a page.
CHUNK_SIZE = 600        # characters per chunk (brief says 800-1000)
CHUNK_OVERLAP = 120     # characters shared between neighbouring chunks (150-200)

# ---------- Retrieval settings ----------
TOP_K = 8               # how many chunks we retrieve for each question
NEIGHBOUR_CHARS = 300   # extra characters sent to Gemini on each side of a chunk (0 = off)
COLLECTION_NAME = "campusnotes"   # name of our collection inside ChromaDB

# ---------- Model settings ----------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"   # turns text into numbers (runs locally, free)
LLM_MODEL_NAME = "gemini-3.5-flash"         # Gemini model that writes the answer
LLM_TEMPERATURE = 0.2   # low = focused and factual, high = more creative


def get_api_key() -> str:
    """
    Find the Gemini API key. Never hard-code it in the code!
    Order of lookup:
      1. Environment variable / .env file  (local development)
      2. Streamlit secrets                 (after deployment)
    Returns an empty string if no key is found.
    """
    key = os.getenv("GEMINI_API_KEY", "")
    if key:
        return key

    try:
        import streamlit as st
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""
