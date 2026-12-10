# CampusNotes AI
 
**Ask questions from your college PDF notes and get answers grounded only in what you uploaded, with the file name, page number and exact passage for every answer.**
 
## Problem Statement
 
Studying from long PDF notes means a lot of scrolling and searching. A general chatbot can answer questions quickly, but it may mix in outside knowledge or invent facts, and it never tells you where an answer came from. For revision, that is a problem: you need answers you can trust and verify.
 
CampusNotes AI solves this with Retrieval-Augmented Generation (RAG). It searches only your uploaded notes, gives the best matching passages to a language model, and shows exactly which PDF and page each answer came from. If the answer is not in your notes, it says so instead of guessing.
 
## Features
 
- Upload one or more PDF files and process them in one click
- Page-by-page text extraction, so every passage keeps its file name and page number
- Overlapping text chunks, so ideas are not cut in half at chunk boundaries
- Local embeddings (SentenceTransformers `all-MiniLM-L6-v2`), so no embedding API cost
- Persistent vector database (ChromaDB), so your notes survive app restarts
- Semantic search that works even with spelling mistakes
- Answers written by Gemini using only the retrieved passages
- Citations: source file name and page numbers for every answer
- Expandable "View retrieved context" section showing the exact passages used
- Clear refusal: "I could not find this information in the uploaded documents."
- Chat history during the session, with Clear chat and Clear database buttons
- Adjustable settings: number of retrieved chunks and answer temperature
- Download the chat history as a text file
- Friendly error messages for unreadable, scanned or locked PDFs
- Built-in evaluation script that measures retrieval accuracy on a set of test questions
- API key kept out of the code (`.env` locally, Streamlit secrets when deployed)
 
## How RAG Works in This Project
 
RAG stands for Retrieval-Augmented Generation. Instead of asking a language model to answer from memory, we first look up the relevant parts of your notes, then ask the model to answer using only those parts. It works like an open-book exam: find the right pages first, then write the answer.
 
**When you upload PDFs (indexing):**
 
1. The text is extracted from each PDF page by page, keeping the file name and page number.
2. Each page is split into overlapping chunks of about 600 characters.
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
 
## Tech Stack
 
| Component | Technology |
|---|---|
| Language | Python 3.12 |
| User interface | Streamlit |
| PDF text extraction | PyMuPDF |
| Embeddings | SentenceTransformers `all-MiniLM-L6-v2` (runs locally) |
| Vector database | ChromaDB (persistent, cosine similarity) |
| Answer generation | Google Gemini API (`gemini-3.5-flash`) via `google-genai` |
| Configuration | python-dotenv (`.env` locally, Streamlit secrets when deployed) |
| Version control | Git and GitHub |
 
The RAG pipeline is written in plain Python without a framework like LangChain, so every step (extract, chunk, embed, store, retrieve, generate) is easy to read and explain.
 
## Project Structure
 
```text
campusnotes-ai/
├── app.py                      # Streamlit web interface
├── requirements.txt            # Python dependencies
├── README.md
├── LICENSE
├── .gitignore
├── .env.example                # Template for your API key (copy to .env)
├── .streamlit/
│   └── secrets.toml.example    # Template for Streamlit Cloud secrets
├── src/
│   ├── config.py               # All settings in one place
│   ├── pdf_processor.py        # Extract text page by page
│   ├── chunker.py              # Split pages into overlapping chunks
│   ├── embeddings.py           # Turn text into embeddings
│   ├── vector_store.py         # ChromaDB storage and search
│   ├── retriever.py            # Find the best chunks for a question
│   ├── llm.py                  # Gemini prompt, answer and citations
│   ├── rag_pipeline.py         # Connects all the steps for the app
│   └── evaluation.py           # Measures retrieval accuracy
├── evaluation/
│   ├── test_questions.json     # Test questions with expected pages
│   └── evaluation_results.csv  # Results of the last evaluation run
└── data/                       # Created at runtime, not committed to Git
    ├── uploaded_pdfs/          # Copies of your uploaded PDFs
    └── chroma_db/              # The vector database
```
 
## Setup Instructions
 
**Requirements:** Python 3.12 (recommended; some newer Python versions do not yet have pre-built packages for ChromaDB's dependencies), Git, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).
 
**Windows (PowerShell):**
 
```powershell
git clone https://github.com/YOUR-USERNAME/campusnotes-ai.git
cd campusnotes-ai
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```
 
**macOS / Linux:**
 
```bash
git clone https://github.com/YOUR-USERNAME/campusnotes-ai.git
cd campusnotes-ai
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```
 
The first install takes several minutes because PyTorch (used by the embedding model) is a large download.
 
## Adding Your API Key Securely
 
1. Create a free API key in [Google AI Studio](https://aistudio.google.com).
2. Copy the template file:
   - Windows: `copy .env.example .env`
   - macOS / Linux: `cp .env.example .env`
3. Open `.env` and replace the placeholder:
 
```text
GEMINI_API_KEY=your_real_key_here
```
 
Rules for keeping the key safe:
 
- Never put the key in the source code, the README, screenshots or GitHub issues.
- `.env` and `.streamlit/secrets.toml` are listed in `.gitignore`, so Git will not upload them.
- If a key is ever exposed, delete it in Google AI Studio and create a new one.
 
## Running the App Locally
 
```powershell
python -m streamlit run app.py
```
 
The app opens at `http://localhost:8501`. The first run downloads the embedding model (about 90 MB).
 
1. Upload one or more PDFs in the sidebar and click **Process PDFs**.
2. Type a question in the chat box.
3. Read the answer, check the cited pages, and open **View retrieved context** to see the exact passages.
4. Use **Clear chat** to reset the conversation or **Clear database** to remove all stored documents.
 
## Evaluation
 
The project includes a script that measures retrieval accuracy: for each test question, does the correct page of the correct PDF appear among the top 5 retrieved chunks?
 
```powershell
python -m src.evaluation
```
 
The questions live in `evaluation/test_questions.json`, and the per-question results are saved to `evaluation/evaluation_results.csv`. To evaluate your own notes, edit the questions file.
 
```text
Retrieval accuracy = (questions where the correct page is in the top 5) / (total questions) x 100
```
 
All runs below use the same 20 questions about one lab report (`comm exp1.pdf`).
 
| Documents stored | Chunk size / overlap | Chunks stored | Questions | Retrieval accuracy |
|---|---|---|---|---|
| 1 PDF | 900 / 180 | 13 | original | 17 / 20 = 85% |
| 1 PDF | 500 / 100 | 23 | original | 15 / 20 = 75% |
| 5 PDFs | 900 / 180 | 207 | original | 11 / 20 = 55% |
| 5 PDFs | 900 / 180 | 207 | name the experiment | 15 / 20 = 75% |
| 5 PDFs | 600 / 120 (current default) | 310 | name the experiment | 15 / 20 = 75% |
 
What the experiments showed:
 
- **More documents made retrieval harder.** The score fell from 85% to 55% when four more lab reports were added. Most of the extra misses were generic questions such as "What is the title of the experiment?", which every report can answer. Rewording eight such questions to name the PN sequence experiment fixed four of them.
- **Five misses remain** (75%). Four are page 2 questions (problem statement, components, and two about the ICs), where pages from other labs outrank the correct page. The fifth is a question about the MATLAB `stem` function, whose code listing is split across pages 7 and 8. The cause of these misses has not been determined yet.
- **Chunk size.** 500 / 100 scored lower than 900 / 180 on the single PDF. The embedding model reads at most 256 tokens per chunk, and with 900 / 180, 48 of 207 chunks (23%) were longer than that. With 600 / 120, 24 of 310 chunks (8%) are, so 600 / 120 is the default: it cuts that truncation without lowering accuracy on these questions.
- **Caveats:** only 20 questions, all about one document, so each question moves the score by 5 points. The evaluation measures retrieval only, not the quality of the written answers.
 
## Deployment
 
The app can be deployed for free on [Streamlit Community Cloud](https://streamlit.io/cloud):
 
1. Push the repository to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account and create a new app.
3. Select the repository and branch, and set the main file to `app.py`.
4. In the advanced settings, choose Python 3.12 and add your key under **Secrets**, using the format in `.streamlit/secrets.toml.example`:
 
```toml
GEMINI_API_KEY = "your_real_key_here"
```
 
5. Click **Deploy**.
 
Notes for deployed apps:
 
- Storage on the free tier is not permanent, so uploaded PDFs and the database may be reset when the app restarts.
- All visitors of one deployed app share the same database, so only upload non-private notes to a public demo.
 
**Live demo:** _add your link here after deploying_
 
## Screenshots
 
_Screenshots will be added here._
 
<!--
After taking screenshots, save them in the assets/ folder, remove the comment markers and edit the file names:
![Answer with sources](assets/answer-with-sources.png)
![Retrieved context](assets/retrieved-context.png)
-->
 
## Limitations
 
- **Text PDFs only.** Scanned PDFs (pictures of pages) contain no extractable text, so they are rejected with a clear message. There is no OCR.
- **No conversation memory.** Each question is answered on its own, so follow-ups like "explain that more" do not work.
- **Text only.** Diagrams, images and tables are not understood, and equations can come out of the PDF garbled.
- **Answers can add small extras.** Despite the strict prompt, the model sometimes rephrases or elaborates slightly beyond the notes. Use **View retrieved context** to verify.
- **Citations follow the model.** The sources list shows the pages the answer mentions; if the answer names no pages, all retrieved pages are shown.
- **Retrieval can miss vague or ambiguous questions**, especially when several similar documents are stored (75% on the test set with 5 lab reports loaded).
- **Long chunks are partly invisible to search.** The embedding model reads only the first 256 tokens of a chunk, and text full of binary strings, equations or code uses many tokens, so some chunks are only partly searchable.
- **Needs internet and an API key.** Gemini free-tier rate limits apply, and model names can be retired over time (this happened during development), in which case `LLM_MODEL_NAME` in `src/config.py` needs updating.
- **One shared database.** All users of one running app see the same stored documents, and the chat history is lost when the page is refreshed.
 
## Future Improvements
 
- Conversation memory and follow-up question handling
- OCR support for scanned PDFs
- A separate database per user
- Hybrid search (keyword plus semantic) and re-ranking of results
- Chunking that follows headings and sections
- A similarity-score cutoff for clearer "not found" answers
- Better handling of tables and equations
- A local model option (for example with Ollama) for fully offline use
- Streaming answers and support for other file types
 
## License
 
This project is licensed under the MIT License (see the `LICENSE` file).
 
 