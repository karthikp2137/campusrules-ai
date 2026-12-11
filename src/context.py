"""
context.py
----------
Adds a little neighbouring text to the retrieved chunks before they go to Gemini.

Why? A chunk can start just after a heading such as "Academically Weak Students".
Without that heading, a limit for some students looks like a limit for everyone.

This does not change how chunks are stored or searched. The extra text always
comes from the same document and the same page as the retrieved chunk.
"""

from src import config
from src import vector_store


def _new_text(previous: str, following: str) -> str:
    """Return `following` without the part that repeats the end of `previous`."""
    for size in range(min(len(previous), len(following)), 0, -1):
        if previous.endswith(following[:size]):
            return following[size:]
    return "\n" + following


def _last_part(text: str, limit: int) -> str:
    """The last `limit` characters, starting at a whole word."""
    if len(text) <= limit:
        return text
    return text[-limit:].partition(" ")[2]


def _first_part(text: str, limit: int) -> str:
    """The first `limit` characters, ending at a whole word."""
    if len(text) <= limit:
        return text
    return text[:limit].rpartition(" ")[0]


def add_neighbour_text(
    chunks: list[dict], limit: int = config.NEIGHBOUR_CHARS
) -> list[dict]:
    """
    Return passages made of the retrieved chunks plus up to `limit` extra
    characters on each side. Retrieved chunks that touch, or have only one
    chunk between them, are joined so the same text is not sent twice.

    Each passage has: text, document_name, page_number.
    Passages keep the search order (best match first).
    """
    if limit <= 0 or not chunks:
        return chunks

    # A chunk ID ends with its position on the page, e.g. "rules_4_2"
    pages = {}
    for chunk in chunks:
        base, _, number = chunk["chunk_id"].rpartition("_")
        key = (chunk["document_name"], chunk["page_number"], base)
        pages.setdefault(key, {})[int(number)] = chunk["text"]

    # Fetch the chunk before and after each retrieved chunk
    wanted = {
        f"{base}_{number + step}"
        for (_, _, base), found in pages.items()
        for number in found
        for step in (-1, 1)
        if number + step >= 0
    }
    stored = vector_store.get_chunks(sorted(wanted))

    passages = {}  # position of the best chunk in the search results -> passage
    order = {chunk["chunk_id"]: i for i, chunk in enumerate(chunks)}

    for (document, page, base), found in pages.items():

        def text_of(number):
            """Text of one chunk on this page, or "" if there is none."""
            if number in found:
                return found[number]
            item = stored.get(f"{base}_{number}")
            if item and (item["document_name"], item["page_number"]) == (document, page):
                return item["text"]
            return ""

        # Group chunk numbers that touch or have a single chunk between them
        groups = []
        for number in sorted(found):
            if groups and number - groups[-1][-1] <= 2:
                groups[-1].append(number)
            else:
                groups.append([number])

        for group in groups:
            text = text_of(group[0])
            for number in range(group[0] + 1, group[-1] + 1):
                text += _new_text(text, text_of(number))

            before = text_of(group[0] - 1)
            if before:
                repeated = len(text_of(group[0])) - len(_new_text(before, text_of(group[0])))
                if repeated > 0:
                    before = before[:-repeated]
                else:
                    before += "\n"
                text = _last_part(before, limit) + text

            after = text_of(group[-1] + 1)
            if after:
                text += _first_part(_new_text(text, after), limit)

            best = min(order[f"{base}_{number}"] for number in group)
            passages[best] = {
                "text": text,
                "document_name": document,
                "page_number": page,
            }

    return [passages[position] for position in sorted(passages)]
