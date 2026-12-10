"""
evaluation.py
-------------
Measures how well the retriever finds the correct page.

For each test question we retrieve the top 5 chunks and check whether the
expected document and page number are among them.
Results are saved to evaluation/evaluation_results.csv.

Run it with:  python -m src.evaluation
"""

import csv
import json

from src import config, vector_store
from src.retriever import retrieve

QUESTIONS_FILE = config.EVALUATION_DIR / "test_questions.json"
RESULTS_FILE = config.EVALUATION_DIR / "evaluation_results.csv"


def load_questions(path=QUESTIONS_FILE) -> list[dict]:
    """Read the test questions from the JSON file."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def run_evaluation(top_k: int = config.TOP_K) -> dict:
    """
    Run every test question through the retriever.

    Returns a dict: rows (one per question), hits, total, accuracy (percent).
    """
    if vector_store.count_chunks() == 0:
        raise RuntimeError(
            "The database is empty. Process your PDFs first, then run the evaluation."
        )

    rows = []
    for item in load_questions():
        results = retrieve(item["question"], top_k)

        # Find the position (rank) of the first chunk from the expected page
        rank = None
        for position, chunk in enumerate(results, start=1):
            if (
                chunk["document_name"] == item["expected_document"]
                and chunk["page_number"] == item["expected_page"]
            ):
                rank = position
                break

        rows.append(
            {
                "question": item["question"],
                "expected_document": item["expected_document"],
                "expected_page": item["expected_page"],
                "correct_page_in_top_k": rank is not None,
                "rank_of_correct_page": rank if rank is not None else "",
                "retrieved_pages": "; ".join(
                    f"{c['document_name']} p{c['page_number']}" for c in results
                ),
                "top_score": results[0]["score"] if results else "",
            }
        )

    hits = sum(1 for row in rows if row["correct_page_in_top_k"])
    total = len(rows)
    accuracy = round(100 * hits / total, 1) if total else 0.0

    save_results(rows)
    return {"rows": rows, "hits": hits, "total": total, "accuracy": accuracy}


def save_results(rows: list[dict]) -> None:
    """Write the per-question results to a CSV file."""
    if not rows:
        return
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    summary = run_evaluation()
    for row in summary["rows"]:
        status = "PASS" if row["correct_page_in_top_k"] else "FAIL"
        print(
            f"{status} | expected page {row['expected_page']} | "
            f"retrieved pages [{row['retrieved_pages']}] | {row['question']}"
        )
    print()
    print(
        f"Retrieval accuracy: {summary['hits']}/{summary['total']} = "
        f"{summary['accuracy']}%"
    )
    print(f"Results saved to: {RESULTS_FILE}")
