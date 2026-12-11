"""
refusal_check.py
----------------
Checks that the app refuses questions the documents cannot answer.

Run it with:  python -m src.refusal_check

Each question in evaluation/not_found_questions.json is asked through the full
pipeline (retrieval + Gemini). A question counts as correctly refused when the
app replies with the standard "I could not find this information" message.
Questions that fail because of a Gemini error (busy, rate limit) are reported
separately and are not counted for or against the app.
"""

import json
import time

from src import config, rag_pipeline


def main() -> None:
    path = config.EVALUATION_DIR / "not_found_questions.json"
    questions = json.loads(path.read_text(encoding="utf-8"))

    refused = 0
    counted = 0
    for question in questions:
        result = rag_pipeline.ask(question)
        if result["error"]:
            status = "ERROR (not counted)"
            detail = result["error"]
        elif result["found"]:
            counted += 1
            status = "FAIL - answered instead of refusing"
            detail = result["answer"][:150].replace("\n", " ")
        else:
            counted += 1
            refused += 1
            status = "PASS - refused"
            detail = ""
        print(f"{status} | {question}" + (f" | {detail}" if detail else ""))
        time.sleep(2)  # stay under the free-tier rate limit

    print(f"\nCorrectly refused: {refused}/{counted} (questions with errors are excluded)")


if __name__ == "__main__":
    main()
