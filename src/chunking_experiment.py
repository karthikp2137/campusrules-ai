"""
chunking_experiment.py
----------------------
Compares different ways of cutting the PDFs into chunks.

For each method we build a temporary index, ask the same test questions, and
check whether the expected document AND page are in the results.

Safe to run:
  - the indexes live only in memory, so data/chroma_db is never opened
  - the PDFs in data/uploaded_pdfs are only read
  - Gemini is not used, because this tests retrieval only

Run it with:  python -m src.chunking_experiment
"""

import csv
import math
import re

import chromadb
from chromadb.config import Settings

from src import config
from src.chunker import split_text
from src.embeddings import embed_query, embed_texts, get_model
from src.evaluation import load_questions
from src.pdf_processor import extract_pages_from_path

RESULTS_FILE = config.EVALUATION_DIR / "chunking_results.csv"
TOP_KS = [1, 3, 5, 8]

SENTENCE_TARGET = 600    # pack whole sentences up to about this many characters
SECTION_MIN = 200        # shorter sections are joined with the next one
SECTION_MAX = 1200       # longer sections are cut at sentence ends


# ---------- Ways of cutting one page into pieces ----------

# A sentence ends at . ! or ? followed by a space or new line and then a capital
# letter, digit, quote or bracket. The (?<!...) parts stop us from cutting after
# short forms such as "B. Tech", "Rs. 500" and "No. 4".
SENTENCE_END = re.compile(
    r"(?<!\b[A-Za-z]\.)(?<!\bRs\.)(?<!\bNo\.)(?<!\bDr\.)(?<!\bSl\.)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(“‘•])"
)

# A new section starts at a numbered or lettered line, for example:
#   "22.6.6 The credits..."   "3. Registration"   "7" (alone)   "iii."   "J. The..."
SECTION_START = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2})+\.?(?:\s|$)|\d{1,2}[.)](?:\s|$)|\d{1,2}$"
    r"|\(?[ivx]{1,5}[.)](?:\s|$)|\(?[A-Za-z][.)]\s)"
)


def split_fixed(size: int, overlap: int):
    """The app's own splitter, with a chosen size and overlap."""
    return lambda text: split_text(text, size, overlap)


def split_sentences(text: str, target: int = SENTENCE_TARGET) -> list[str]:
    """Pack whole sentences together until the next one would pass the target."""
    sentences = []
    for sentence in SENTENCE_END.split(text):
        # Tables have no full stops, so a "sentence" can be huge. Cut those.
        if len(sentence) > target:
            sentences.extend(split_text(sentence, target, 0))
        else:
            sentences.append(sentence)

    chunks, current = [], ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > target:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current.strip():
        chunks.append(current)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def split_sections(text: str) -> list[str]:
    """Cut at blank lines and numbered headings, then fix very short or long ones."""
    sections = [[]]
    for line in text.split("\n"):
        if not line.strip() or SECTION_START.match(line):
            sections.append([])
        if line.strip():
            sections[-1].append(line)

    chunks, current = [], ""
    for lines in sections:
        section = "\n".join(lines)
        if not section:
            continue
        current = f"{current}\n{section}" if current else section
        if len(current) >= SECTION_MIN:
            chunks.append(current)
            current = ""
    if current:
        # A short leftover at the end of the page joins the chunk before it.
        if chunks:
            chunks[-1] += "\n" + current
        else:
            chunks.append(current)

    result = []
    for chunk in chunks:
        if len(chunk) > SECTION_MAX:
            result.extend(split_sentences(chunk, SECTION_MAX))
        else:
            result.append(chunk)
    return result


METHODS = {
    "Fixed 600/120 (baseline)": split_fixed(600, 120),
    "Fixed 300/60": split_fixed(300, 60),
    "Fixed 900/180": split_fixed(900, 180),
    "Sentence-based (~600)": split_sentences,
    "Paragraph/heading-based": split_sections,
    "One chunk per page": lambda text: [text],
}


# ---------- Running one method ----------

def load_pages(questions: list[dict]) -> list[dict]:
    """Read the PDFs that the test questions are about."""
    names = sorted({item["expected_document"] for item in questions})
    pages = []
    for name in names:
        pages.extend(extract_pages_from_path(config.UPLOAD_DIR / name))
    return pages


def find_rank(results: list[dict], item: dict) -> int | None:
    """Position of the first chunk from the expected document and page."""
    for position, meta in enumerate(results, start=1):
        if (
            meta["document_name"] == item["expected_document"]
            and meta["page_number"] == item["expected_page"]
        ):
            return position
    return None


def run_method(client, number, split, pages, questions, query_vectors) -> dict:
    """Build a temporary index for one method, test it, then delete the index."""
    texts, metas = [], []
    for page in pages:
        for piece in split(page["text"]):
            texts.append(piece)
            metas.append(
                {
                    "document_name": page["document_name"],
                    "page_number": page["page_number"],
                    "length": len(piece),
                }
            )

    # The embedding model ignores everything after its token limit.
    model = get_model()
    tokens = model.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
    cut_off = sum(len(ids) > model.max_seq_length for ids in tokens)

    name = f"chunking_experiment_{number}"
    collection = client.create_collection(
        name=name, configuration={"hnsw": {"space": "cosine"}}
    )
    try:
        vectors = embed_texts(texts)
        for start in range(0, len(texts), 500):
            stop = start + 500
            collection.add(
                ids=[str(i) for i in range(start, min(stop, len(texts)))],
                embeddings=vectors[start:stop],
                metadatas=metas[start:stop],
            )

        # Rank every chunk, so we also know how far down a missed page was.
        ranks, top_text = [], []
        for item, vector in zip(questions, query_vectors):
            found = collection.query(
                query_embeddings=[vector],
                n_results=len(texts),
                include=["metadatas"],
            )["metadatas"][0]
            ranks.append(find_rank(found, item))
            top_text.append(sum(meta["length"] for meta in found[: max(TOP_KS)]))
    finally:
        client.delete_collection(name)

    return {
        "ranks": ranks,
        "chunks": len(texts),
        "avg_length": round(sum(map(len, texts)) / len(texts)),
        "avg_top_text": round(sum(top_text) / len(top_text)),
        "cut_off": round(100 * cut_off / len(texts), 1),
    }


# ---------- Comparing methods ----------

def is_hit(rank: int | None, top_k: int) -> bool:
    return rank is not None and rank <= top_k


def compare(ranks, baseline_ranks, top_k: int) -> tuple[int, int, float]:
    """
    Compare a method with the baseline, question by question.

    Returns: questions gained, questions lost, and the p-value (exact McNemar
    test): the chance of a split at least this uneven if both methods were
    really equally good. Below 0.05 is the usual sign of a real difference.
    """
    pairs = [(is_hit(a, top_k), is_hit(b, top_k)) for a, b in zip(ranks, baseline_ranks)]
    gained = sum(new and not old for new, old in pairs)
    lost = sum(old and not new for new, old in pairs)
    changed = gained + lost
    if changed == 0:
        return 0, 0, 1.0
    tail = sum(math.comb(changed, i) for i in range(min(gained, lost) + 1))
    return gained, lost, min(1.0, 2 * tail / 2**changed)


def run_experiment() -> dict[str, dict]:
    questions = load_questions()
    pages = load_pages(questions)
    query_vectors = [embed_query(item["question"]) for item in questions]

    # An "ephemeral" client keeps everything in memory and never writes to disk.
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    results = {}
    for number, (name, split) in enumerate(METHODS.items()):
        results[name] = run_method(client, number, split, pages, questions, query_vectors)
    print(f"Temporary indexes left: {len(client.list_collections())}")

    save_results(results, len(questions))
    print_report(results, questions)
    return results


def save_results(results: dict[str, dict], total: int) -> None:
    """Write one row per method to a CSV file."""
    rows = []
    for name, result in results.items():
        row = {
            "method": name,
            "chunks": result["chunks"],
            "avg_chunk_chars": result["avg_length"],
        }
        for k in TOP_KS:
            hits = sum(is_hit(rank, k) for rank in result["ranks"])
            row[f"hits_top_{k}"] = f"{hits}/{total}"
            row[f"hit_rate_top_{k}_percent"] = round(100 * hits / total, 1)
        row["avg_chars_in_top_8"] = result["avg_top_text"]
        row["chunks_too_long_for_model_percent"] = result["cut_off"]
        rows.append(row)

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_report(results: dict[str, dict], questions: list[dict]) -> None:
    """Show the table, the misses, and the comparison with the baseline."""
    total = len(questions)
    baseline = next(iter(results.values()))

    print(f"\n{'Method':26}{'Chunks':>7}{'Avg len':>8}", end="")
    print("".join(f"{'Top ' + str(k):>8}" for k in TOP_KS), end="")
    print(f"{'Text in top 8':>15}{'Too long':>10}")
    for name, result in results.items():
        hits = [sum(is_hit(rank, k) for rank in result["ranks"]) for k in TOP_KS]
        print(f"{name:26}{result['chunks']:>7}{result['avg_length']:>8}", end="")
        print("".join(f"{f'{h}/{total}':>8}" for h in hits), end="")
        print(f"{result['avg_top_text']:>15}{result['cut_off']:>9}%")

    print("\nMissed at top 8 (with the rank of the correct page):")
    for name, result in results.items():
        print(f"\n{name}")
        for item, rank in zip(questions, result["ranks"]):
            if not is_hit(rank, max(TOP_KS)):
                print(
                    f"  rank {rank} | {item['expected_document']} "
                    f"p{item['expected_page']} | {item['question']}"
                )

    print("\nCompared with the baseline (gained / lost questions, p-value):")
    for name, result in list(results.items())[1:]:
        parts = []
        for k in TOP_KS:
            gained, lost, p = compare(result["ranks"], baseline["ranks"], k)
            parts.append(f"top {k}: +{gained}/-{lost} p={p:.2f}")
        print(f"  {name:26}" + "   ".join(parts))


if __name__ == "__main__":
    run_experiment()
