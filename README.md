# CampusRules AI
 
**Ask questions about college rules and policies and get answers grounded only in the official PDFs you uploaded, with the file name, page number and exact passage for every answer.**
 
## Problem Statement
 
Academic rules, fee notices and policy circulars are long PDFs, and the answer to a simple question (How many credits can I register for? What is the penalty for this?) is buried on one page. A general chatbot answers quickly but may invent a limit, quote another college's rule, or give no source. For rules, a wrong number is worse than no answer, so you need an answer you can check against the page it came from.
 
CampusRules AI solves this with Retrieval-Augmented Generation (RAG). It searches only the uploaded documents, gives the best matching passages to a language model with strict instructions to keep every number and condition exactly as written, and shows which PDF and page each answer came from. If the answer is not in the documents, it says so instead of guessing. It is a lookup aid, not official advice: rules change, so confirm anything important with the official source.
 
## Features
 
- Upload one or more PDF files and process them in one click
- Page-by-page text extraction, so every passage keeps its file name and page number
- Overlapping text chunks, so ideas are not cut in half at chunk boundaries
- Local embeddings (SentenceTransformers `all-MiniLM-L6-v2`), so no embedding API cost
- Persistent vector database (ChromaDB), so your documents survive app restarts
- Semantic search that works even with spelling mistakes
- Answers written by Gemini using only the retrieved passages
- Citations: source file name and page numbers for every answer
- Expandable "View retrieved context" section showing the passages the search found
- Clear refusal: "I could not find this information in the uploaded documents."
- Chat history during the session, with Clear chat and Clear database buttons
- Adjustable settings: number of retrieved chunks and answer temperature
- Download the chat history as a text file
- Friendly error messages for unreadable, scanned or locked PDFs
- Built-in evaluation script that measures retrieval accuracy on a set of test questions
- API key kept out of the code (`.env` locally, Streamlit secrets when deployed)
 
## How RAG Works in This Project
 
RAG stands for Retrieval-Augmented Generation. Instead of asking a language model to answer from memory, we first look up the relevant parts of your documents, then ask the model to answer using only those parts. It works like an open-book exam: find the right pages first, then write the answer.
 
**When you upload PDFs (indexing):**
 
1. The text is extracted from each PDF page by page, keeping the file name and page number.
2. Each page is split into overlapping chunks of about 600 characters.
3. Each chunk is converted into an embedding, a list of numbers that captures its meaning.
4. The chunks, embeddings and page information are stored in ChromaDB on disk.
 
**When you ask a question (answering):**
 
1. Your question is converted into an embedding with the same model.
2. ChromaDB finds the chunks whose meaning is closest to the question (semantic search; the 8 closest by default).
3. Those chunks, with up to 300 characters of neighbouring text from the same page on each side (so section headings are not lost), and your question are sent to Gemini with strict instructions: use only this context, never invent facts, and reply "I could not find this information in the uploaded documents." if the answer is missing.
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
campusrules-ai/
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
│   ├── context.py              # Adds neighbouring text before asking Gemini
│   ├── llm.py                  # Gemini prompt, answer and citations
│   ├── rag_pipeline.py         # Connects all the steps for the app
│   ├── evaluation.py           # Measures retrieval accuracy
│   ├── refusal_check.py        # Checks the app refuses unanswerable questions
│   └── chunking_experiment.py  # Compares ways of cutting PDFs into chunks
├── evaluation/
│   ├── test_questions.json     # Policy test questions with expected pages
│   ├── test_questions_labs.json # Earlier lab-report test questions
│   ├── not_found_questions.json # Questions the documents cannot answer
│   ├── evaluation_results.csv  # Results of the last evaluation run
│   └── chunking_results.csv    # Results of the chunking comparison
└── data/                       # Created at runtime, not committed to Git
    ├── uploaded_pdfs/          # Copies of your uploaded PDFs
    └── chroma_db/              # The vector database
```
 
## Setup Instructions
 
**Requirements:** Python 3.12 (recommended; some newer Python versions do not yet have pre-built packages for ChromaDB's dependencies), Git, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).
 
**Windows (PowerShell):**
 
```powershell
git clone https://github.com/karthikp2137/campusrules-ai.git
cd campusrules-ai
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```
 
**macOS / Linux:**
 
```bash
git clone https://github.com/karthikp2137/campusrules-ai.git
cd campusrules-ai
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
 
The project includes a script that measures retrieval accuracy: for each test question, does the correct page of the correct PDF appear among the top 8 retrieved chunks?
 
```powershell
python -m src.evaluation
```
 
The questions live in `evaluation/test_questions.json`, and the per-question results are saved to `evaluation/evaluation_results.csv`. To evaluate your own documents, edit the questions file. The current file holds 27 questions about three IIT Kharagpur rulebooks; `evaluation/test_questions_labs.json` keeps the earlier 45-question set about lab reports.

A second script checks the refusal rule: `python -m src.refusal_check` asks the questions in `evaluation/not_found_questions.json` (topics the documents do not cover, such as a mess menu or a Wi-Fi password) and reports how many the app correctly refuses.
 
```text
Retrieval accuracy = (questions where the correct page is in the top 8) / (total questions) x 100
```
 
### Policy questions (current results)

Measured with chunk size 600 / overlap 120 and the top 8 chunks, with all three PDFs (990 chunks) in the database:

| PDF | Pages | Chunks stored | Questions | Correct page in top 8 |
|---|---|---|---|---|
| `SYGNUS-JUNE2026-STUDENTCOPY15-48.pdf` | 34 | 408 | 10 | 10 / 10 |
| `regulation_UG_corrected.pdf` | 69 | 490 | 7 | 7 / 7 |
| `UGAdmManual2024.pdf` | 32 | 92 | 10 | 7 / 10 |
| **Total** | **135** | **990** | **27** | **24 / 27 = 88.9%** |

**Refusal check:** 6 / 6 questions that the documents do not cover were correctly refused (each asked once; the sixth was run separately). An earlier question about campus parking was replaced with one about canteen hours, because the admission manual does contain a vehicle rule.

**Remaining misses:** all three are about `UGAdmManual2024.pdf`.

| Question | Correct page | Rank of the correct page |
|---|---|---|
| When did classes begin for first-year UG students admitted in 2024? | 10 | 9 |
| Which email address can first-year students contact for the Admission and Registration Unit? | 10 | 10 |
| What must a new student do with the printed ERP profile before submitting it to the Registration desk? | 25 | 23 |

The first two are near misses, just outside the top 8. The cause of the misses has not been determined.

Caveats:

- 27 questions is a small set: each question moves the score by almost 4 points. Six refusal questions is smaller still.
- The accuracy figure covers retrieval only, not the quality of the written answers.
- The questions are tied to exact file names and page numbers. A different edition of the SYGNUS PDF has other page numbers and lacks some of the answers, so its questions fail even when the search works.

### Chunking comparison

I compared six ways of cutting the PDFs into chunks, using the same 27 policy questions and the same three PDFs. A hit means that the expected page of the expected PDF is in the results.

| Method | Chunks | Average length (characters) | Top 1 | Top 3 | Top 5 | Top 8 |
|---|---|---|---|---|---|---|
| Fixed 600 / 120 (current default) | 990 | 494 | 21 / 27 (77.8%) | 23 / 27 (85.2%) | 24 / 27 (88.9%) | 24 / 27 (88.9%) |
| Fixed 300 / 60 | 2005 | 248 | 21 / 27 (77.8%) | 23 / 27 (85.2%) | 24 / 27 (88.9%) | 25 / 27 (92.6%) |
| Fixed 900 / 180 | 675 | 717 | 19 / 27 (70.4%) | 24 / 27 (88.9%) | 26 / 27 (96.3%) | 26 / 27 (96.3%) |
| Sentence-based (up to about 600) | 845 | 458 | 20 / 27 (74.1%) | 23 / 27 (85.2%) | 24 / 27 (88.9%) | 25 / 27 (92.6%) |
| Paragraph / heading-based | 914 | 423 | 21 / 27 (77.8%) | 25 / 27 (92.6%) | 25 / 27 (92.6%) | 25 / 27 (92.6%) |
| One chunk per page | 135 | 2873 | 16 / 27 (59.3%) | 21 / 27 (77.8%) | 23 / 27 (85.2%) | 24 / 27 (88.9%) |

**I kept fixed 600 / 120, because no method clearly beat it.** The best gain was 2 questions out of 27, which is within chance, so this test does not pick a winner.

- **Fixed 900 / 180** had the best top 8 score but a worse top 1 score than the default, and its top 8 chunks send about 45% more text to Gemini.
- **Paragraph / heading-based** looked promising: it had the best top 3 score, and its top 8 chunks hold about 25% less text than the default.
- **One chunk per page** did worst: it was lowest at top 1, 3 and 5, and only tied with the default at top 8 while sending about six times more text.
- **Every method missed the printed ERP profile question** at top 8, so changing the chunking alone does not fix it.
- **A hit only shows that the right page was found**, not that the chunk contained the answer or that the written answer was correct.

The code is in `src/chunking_experiment.py` and the table is saved to `evaluation/chunking_results.csv`. The script needs the three PDFs in `data/uploaded_pdfs`. It uses temporary in-memory indexes, so it does not change the app's database, and it does not use Gemini. Run it with:

```powershell
python -m src.chunking_experiment
```

### Earlier results: lab reports (history)

These results are from when the app was used on lab reports. They use different documents and questions, so they should not be compared directly with the policy score above.

The first five rows use 20 questions about one lab report (`comm exp1.pdf`). The last two rows use the expanded set of 45 questions (those 20 plus 25 about the other four lab reports).

| Documents stored | Chunk size / overlap | Chunks stored | Questions | Chunks checked | Retrieval accuracy |
|---|---|---|---|---|---|
| 1 PDF | 900 / 180 | 13 | 20, original | top 5 | 17 / 20 = 85% |
| 1 PDF | 500 / 100 | 23 | 20, original | top 5 | 15 / 20 = 75% |
| 5 PDFs | 900 / 180 | 207 | 20, original | top 5 | 11 / 20 = 55% |
| 5 PDFs | 900 / 180 | 207 | 20, name the experiment | top 5 | 15 / 20 = 75% |
| 5 PDFs | 600 / 120 | 310 | 20, name the experiment | top 5 | 15 / 20 = 75% |
| 5 PDFs | 600 / 120 | 310 | 45 | top 5 | 33 / 45 = 73% |
| 5 PDFs | 600 / 120 (current default) | 310 | 45 | top 8 (current default) | 39 / 45 = 87% |

How accuracy changes with the number of chunks checked (45 questions, 5 PDFs stored):

| Chunks checked | Top 3 | Top 5 | Top 8 | Top 10 | Top 15 |
|---|---|---|---|---|---|
| Correct page found | 28 / 45 (62%) | 33 / 45 (73%) | 39 / 45 (87%) | 40 / 45 (89%) | 42 / 45 (93%) |

Results per PDF at top 8: `comm exp1.pdf` 16 / 20, `Delta_Modulation_Lab_Report.pdf` 4 / 6, `Expt5_QPSK_Lab_Report.pdf` 6 / 6, `exp3doc.pdf` 6 / 6, `rpexp2.pdf` 7 / 7.

What the experiments showed:

- **More documents made retrieval harder.** The score fell from 85% to 55% when four more lab reports were added. Most of the extra misses were generic questions such as "What is the title of the experiment?", which every report can answer. Rewording eight such questions to name the PN sequence experiment fixed four of them.
- **Checking 8 chunks instead of 5 raised accuracy from 73% to 87%.** For each missed question I measured where the correct page ranked. Seven of the twelve misses at top 5 were near misses (rank 6 to 10), so retrieving a few more chunks caught them. Going from 8 to 10 added only one more question, so 8 is the default. The cost is that Gemini receives more text per question, and the sources list is filtered to the pages the answer cites so it stays short.
- **Six misses remain at top 8.** Four are page 2 questions about `comm exp1.pdf` (problem statement, components, and the two IC questions), where pages from other labs outrank the correct page; the delta modulation conclusion (page 11) and a delta modulation MATLAB code question (page 17) are the other two. The missed pages are mostly short sections (problem statement, conclusion) or code listings. The exact cause has not been determined.
- **Chunk size.** 500 / 100 scored lower than 900 / 180 on the single PDF. The embedding model reads at most 256 tokens per chunk, and with 900 / 180, 48 of 207 chunks (23%) were longer than that. With 600 / 120, 24 of 310 chunks (8%) are, so 600 / 120 is the default: it cuts that truncation without lowering accuracy on these questions.
- **Caveats:**
  - 45 questions is still small, so each question moves the score by about 2 points.
  - I chose 8 chunks after looking at how these same questions ranked, so the 87% is somewhat optimistic for new questions.
  - Top 8 and top 5 are different measures (a wider net is an easier test), so the two scores should not be read as the same metric improving.
  - The evaluation measures retrieval only, not the quality of the written answers.
  - That the app replies "I could not find this information in the uploaded documents." to questions the notes cannot answer was checked by hand for the lab reports, not by a script.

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
- All visitors of one deployed app share the same database, so only upload public documents to a public demo.
 
**Live demo:** https://campusrules-ai-gftmgyiupvkgknbbaltqzz.streamlit.app/

> **Note:** the free demo may be asleep and take 1 to 3 minutes to wake up. It also shares a free Gemini quota of about 20 questions a day, so it may stop answering for a while.
 
## Screenshots

**Home screen:** upload rulebook PDFs in the sidebar and type a question in the box at the bottom.

![Home screen](assets/home.png)

**Answer with sources:** a question about Double Major credits, with the PDF name and page number cited for each rule.

![Answer with sources](assets/answer.png)

**Retrieved context:** the passages the search found on page 4 of the PDF, each with its similarity score.

![Retrieved context](assets/context.png)

**Question not in the documents:** asked about canteen opening hours, the app says it could not find the information instead of guessing.

![Not found](assets/not-found.png)

## Limitations
 
- **Text PDFs only.** Scanned PDFs (pictures of pages) contain no extractable text, so they are rejected with a clear message. There is no OCR.
- **No conversation memory.** Each question is answered on its own, so follow-ups like "explain that more" do not work.
- **Answers can be incomplete.** The model sees only the retrieved passages. For example, "How many credits can a student register for in a semester?" now correctly says that the 24 and 21/23 credit limits are for academically weak students, but it does not mention the separate rules for other students on pages 27-28 of the UG regulations.
- **Text only.** Diagrams, images and tables are not understood, and equations can come out of the PDF garbled.
- **Answers can add small extras.** Despite the strict prompt, the model sometimes rephrases or elaborates slightly beyond the documents. Use **View retrieved context** to verify.
- **Rules documents can be outdated or overlap.** A rulebook from one year and a circular from another may state different limits. The prompt tells the model to flag disagreements, but it cannot know which document is current, so check the official source.
- **Citations follow the model.** The sources list shows the pages the answer mentions; if the answer names no pages, all retrieved pages are shown.
- **Retrieval can miss vague or ambiguous questions**, especially when several similar documents are stored (87% at top 8 on the 45-question test set with 5 lab reports loaded, 73% at top 5).
- **Long chunks are partly invisible to search.** The embedding model reads only the first 256 tokens of a chunk, and text full of binary strings, equations or code uses many tokens, so some chunks are only partly searchable.
- **Needs internet and an API key.** Gemini free-tier rate limits apply, temporary 503 "busy" errors are retried twice before an error is shown, and model names can be retired over time (this happened during development), in which case `LLM_MODEL_NAME` in `src/config.py` needs updating.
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
 
 