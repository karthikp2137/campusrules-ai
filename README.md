\# CampusNotes AI



\*\*Ask questions from your college PDF notes and get answers grounded only in what you uploaded, with the file name, page number and exact passage for every answer.\*\*



\## Problem Statement



Studying from long PDF notes means a lot of scrolling and searching. A general chatbot can answer questions quickly, but it may mix in outside knowledge or invent facts, and it never tells you where an answer came from. For revision, that is a problem: you need answers you can trust and verify.



CampusNotes AI solves this with Retrieval-Augmented Generation (RAG). It searches only your uploaded notes, gives the best matching passages to a language model, and shows exactly which PDF and page each answer came from. If the answer is not in your notes, it says so instead of guessing.



\## Features



\- Upload one or more PDF files and process them in one click

\- Page-by-page text extraction, so every passage keeps its file name and page number

\- Overlapping text chunks, so ideas are not cut in half at chunk boundaries

\- Local embeddings (SentenceTransformers `all-MiniLM-L6-v2`), so no embedding API cost

\- Persistent vector database (ChromaDB), so your notes survive app restarts

\- Semantic search that works even with spelling mistakes

\- Answers written by Gemini using only the retrieved passages

\- Citations: source file name and page numbers for every answer

\- Expandable "View retrieved context" section showing the exact passages used

\- Clear refusal: "I could not find this information in the uploaded documents."

\- Chat history during the session, with Clear chat and Clear database buttons

\- Adjustable settings: number of retrieved chunks and answer temperature

\- Download the chat history as a text file

\- Friendly error messages for unreadable, scanned or locked PDFs

\- Built-in evaluation script that measures retrieval accuracy on a set of test questions

\- API key kept out of the code (`.env` locally, Streamlit secrets when deployed)

## How RAG Works in This Project

RAG stands for Retrieval-Augmented Generation. Instead of asking a language model to answer from memory, we first look up the relevant parts of your notes, then ask the model to answer using only those parts. It works like an open-book exam: find the right pages first, then write the answer.

**When you upload PDFs (indexing):**

1. The text is extracted from each PDF page by page, keeping the file name and page number.
2. Each page is split into overlapping chunks of about 900 characters.
3. Each chunk is converted into an embedding, a list of numbers that captures its meaning.
4. The chunks, embeddings and page information are stored in ChromaDB on disk.

**When you ask a question (answering):**

1. Your question is converted into an embedding with the same model.
2. ChromaDB finds the chunks whose meaning is closest to the question (semantic search).
3. Those chunks and your question are sent to Gemini with strict instructions: use only this context, never invent facts, and reply "I could not find this information in the uploaded documents." if the answer is missing.
4. The app shows the answer, the pages it cites, and the exact retrieved passages.

## Architecture

```mermaid
flowchart TD
    subgraph A["Indexing: when you upload PDFs"]
        direction TB
        A1["PDF upload"] --> A2["Extract text page by page"]
        A2 --> A3["Split into overlapping chunks"]
        A3 --> A4["Create embeddings (all-MiniLM-L6-v2)"]
        A4 --> A5[("ChromaDB vector database")]
    end
    subgraph B["Answering: when you ask a question"]
        direction TB
        B1["User question"] --> B2["Embed the question"]
        B2 --> B3["Semantic search: top-k chunks"]
        B3 --> B4["Question + chunks sent to Gemini"]
        B4 --> B5["Answer + sources + retrieved passages"]
    end
    A5 -.-> B3
```

