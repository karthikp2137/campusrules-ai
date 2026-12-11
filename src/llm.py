"""
llm.py
------
Sends the question and the retrieved chunks to Gemini and returns the answer.

This is the "G" (Generation) in RAG.
The system prompt forces Gemini to answer ONLY from the notes we give it.
"""

import time
from google import genai
from google.genai import types

from src import config

MAX_RETRIES = 2  # extra tries when Gemini says 503 (busy)
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded documents."

SYSTEM_PROMPT = f"""You are a rules and policy assistant for college students.

Answer the user's question using ONLY the provided excerpts from the institute's official documents (rulebooks, regulations, manuals and circulars).

Rules:
1. Do not use outside knowledge.
2. If the answer is not present in the context, reply exactly:
   "{NOT_FOUND_MESSAGE}"
3. State the rule as written. Keep every number, limit, deadline, amount, condition and exception exactly as in the text. Never round, guess or fill gaps.
4. Start with a direct answer in one or two sentences, then list any conditions, exceptions or approvals as short bullet points.
5. Cite the source document name and page number for each rule you state.
6. If excerpts from different documents disagree, or seem to come from different years, say so and name each document. Do not silently pick one.
7. Do not give advice beyond what the documents say. If a case needs someone's approval, say who the documents name as the approver.
8. In your first sentence, say which group of students a rule applies to, including when only a section heading says so. Never present a rule for one group as a rule for all students.
"""


def build_context(chunks: list[dict]) -> str:
    """Join the retrieved chunks into one text block, labelling each source."""
    parts = []
    for chunk in chunks:
        label = f"[Source: {chunk['document_name']}, page {chunk['page_number']}]"
        parts.append(f"{label}\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def unique_sources(chunks: list[dict]) -> list[dict]:
    """List each (document, page) pair once, in a tidy order."""
    pairs = {(c["document_name"], c["page_number"]) for c in chunks}
    return [
        {"document_name": name, "page_number": page}
        for name, page in sorted(pairs)
    ]
def cited_sources(answer: str, chunks: list[dict]) -> list[dict]:
    """
    Keep only the sources whose page number the answer actually mentions,
    for example "(Source: notes.pdf, page 4)" or "pages 4, 7".
    If no page numbers can be found in the answer, show all retrieved sources.
    """
    import re

    cited_pages = set()
    pattern = r"pages?\s*(\d+(?:\s*,?\s*(?:and|&)?\s*\d+)*)"
    for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
        cited_pages.update(int(n) for n in re.findall(r"\d+", match.group(1)))

    all_sources = unique_sources(chunks)
    if not cited_pages:
        return all_sources

    # Documents whose file name appears in the answer (empty if none is named)
    answer_lower = answer.lower()
    named_docs = {
        s["document_name"]
        for s in all_sources
        if s["document_name"].lower() in answer_lower
    }

    matched = [
        s for s in all_sources
        if s["page_number"] in cited_pages
        and (not named_docs or s["document_name"] in named_docs)
    ]
    return matched or all_sources


def generate_answer(
    question: str,
    chunks: list[dict],
    temperature: float = config.LLM_TEMPERATURE,
) -> dict:
    """
    Ask Gemini to answer using only the given chunks.

    Returns a dict:
        answer  - the answer text ("" if there was an error)
        sources - list of {"document_name", "page_number"}
        error   - an error message, or None if everything worked
    """
    # Nothing was retrieved, so there is nothing to answer from.
    if not chunks:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "error": None}

    api_key = config.get_api_key()
    if not api_key:
        return {
            "answer": "",
            "sources": [],
            "error": "Gemini API key not found. Add GEMINI_API_KEY to your .env file.",
        }

    user_message = (
        f"Context from the student's notes:\n\n{build_context(chunks)}\n\n"
        f"Question: {question}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=config.LLM_MODEL_NAME,
                    contents=user_message,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=temperature,
                    ),
                )
                break
            except Exception as api_error:
                text = str(api_error)
                busy = "503" in text or "UNAVAILABLE" in text
                if busy and attempt < MAX_RETRIES:
                    time.sleep(2 * (attempt + 1))  # wait 2s, then 4s
                    continue
                raise
        answer = (response.text or "").strip()
    except Exception as error:
        message = str(error)
        if "429" in message or "quota" in message.lower():
            friendly = "Gemini rate limit reached. Please wait a minute and try again."
        elif "404" in message or "not found" in message.lower():
            friendly = (
                f"Gemini model '{config.LLM_MODEL_NAME}' was not found. "
                "Check LLM_MODEL_NAME in config.py."
            )
        elif "API key" in message or "401" in message or "403" in message:
            friendly = "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
        elif "503" in message or "UNAVAILABLE" in message:
            friendly = "Gemini is busy right now. Please try again in a few seconds."
        else:
            friendly = f"Could not get an answer from Gemini: {message[:200]}"
        return {"answer": "", "sources": [], "error": friendly}

    if not answer:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "error": None}

    # If the model says the answer is not in the notes, show no sources.
    if NOT_FOUND_MESSAGE.lower() in answer.lower():
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "error": None}

    return {"answer": answer, "sources": cited_sources(answer, chunks), "error": None}