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

