"""Answer one question from its retrieved chunks, citing the chunks after each sentence.

The model sees the chunks numbered ``[1]`` to ``[K]`` and cites those numbers. The code then
checks the reply sentence by sentence: a sentence without a source number is removed, and so
is one with a number or section number (``30``, ``1:12``, ``1011.5.2``) that neither the
question nor the sources it cites contain. If nothing is left, the question is refused. The
cited sources are renumbered ``[1]``, ``[2]`` ... in the order they are first cited.

The fixed notes for the cited chunks (labels, accessibility, the residential code) are added
by the code, not written by the model. Each question is answered on its own; earlier
questions are not sent.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from sfcode.config import load_settings
from sfcode.retrieval.base import Retriever, index_text
from sfcode.schema import Chunk

K = 5  # chunks given to the model
_MAX_TOKENS = 800  # longest answer the model may write
_TIMEOUT = 90  # seconds to wait for the model; the chat page gives up after 120
NO_ANSWER = "NO_ANSWER"
REFUSAL = "The regulations collected here do not answer this question."

_INSTRUCTIONS = f"""You answer questions about San Francisco and California building regulations.
Use only the numbered sources below; never add facts from anywhere else.
After every sentence, write the numbers of the sources it comes from, such as [1] or [2][3].
A sentence without them is removed, so do not write headings or introductions.
Copy numbers, units and section numbers exactly as the sources write them.
If the sources do not answer the question, reply with only: {NO_ANSWER}"""

# "[3]", or "[1, 3]" when the model puts several numbers in one bracket
_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# the end of a cited sentence: one or more markers and the punctuation after them, " [1][2]."
_CITED_END = re.compile(r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])+[.;:!?]?")
# between two sentences: "... 30 feet. The ..."; "U.S. Department" is not cut
_SENTENCE_GAP = re.compile(r"(?<=[a-z0-9)][.!?])(?=\s+[A-Z(])")
_LIST_MARK = re.compile(r"\s*(?:[-*]|\d+[.)])\s+")  # "- ", "* ", "2. ", "3) "
# a value or a section number: "30", "1st", "1:12", "3/4", "1011.5.2", "11B-404.2"
_VALUE = re.compile(r"\d[\dA-Za-z]*(?:[.:/-]\d[\dA-Za-z]*)*")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")  # the comma in "1,000"
# a section of chapter 11A ("1102A.3") or 11B ("11B-404.2") of the building code
_ACCESSIBILITY_SECTION = re.compile(r"11B-|11\d\dA(?:\.|$)")


def answer(question: str, retriever: Retriever, chunks: Mapping[str, Chunk]) -> dict[str, Any]:
    """Answer ``question``: ``{"answer", "citations", "refused", "notes"}``.

    ``answer`` cites ``[1]``, ``[2]`` ..., the positions in ``citations`` (chunk ids);
    ``notes`` holds the fixed notes, such as ``"[2]: Advisory text from ..."``.
    """
    hits = retriever.search(question, K)
    if not hits:
        return _refused()
    sources = []
    for hit in hits:
        sources.append(chunks[hit.chunk_id])

    reply = _complete(_messages(question, sources))
    if NO_ANSWER in reply:
        return _refused()
    text, citations = _renumber(_supported(reply, question, sources), sources)
    if not citations:
        return _refused()
    cited = []
    for chunk_id in citations:
        cited.append(chunks[chunk_id])
    return {"answer": text, "citations": citations, "refused": False, "notes": _notes(cited)}


def _refused() -> dict[str, Any]:
    return {"answer": REFUSAL, "citations": [], "refused": True, "notes": []}


def _messages(question: str, sources: Sequence[Chunk]) -> list[dict[str, str]]:
    """The model's instructions, then the numbered chunks and the question."""
    parts = []
    for n, chunk in enumerate(sources, start=1):
        parts.append(f"[{n}] {_source_text(chunk)}")
    content = "Sources:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"
    return [
        {"role": "system", "content": _INSTRUCTIONS},
        {"role": "user", "content": content},
    ]


def _source_text(chunk: Chunk) -> str:
    """One source as the model sees it, without its number."""
    title = index_text(chunk).split("\n", 1)[0]  # doc_title > heading_path > section title
    return f"{title} ({chunk.version}; {chunk.chunk_id})\n{chunk.text}"


def _supported(reply: str, question: str, sources: Sequence[Chunk]) -> str:
    """Keep the sentences that cite a source and whose values are in it or in ``question``."""
    lines: list[str] = []
    for line in reply.strip().split("\n"):
        if not line.strip():
            if lines and lines[-1]:
                lines.append("")  # keep one blank line between paragraphs
            continue
        mark = _LIST_MARK.match(line)
        prefix = ""
        if mark:
            prefix = mark[0]
        kept = ""
        for sentence, numbers in _sentences(line[len(prefix) :]):
            if _values_found(sentence, numbers, question, sources):
                kept += sentence
        if kept.strip():
            lines.append(prefix + kept.strip())
    return "\n".join(lines).strip()


def _sentences(line: str) -> list[tuple[str, list[int]]]:
    """Cut one line into sentences, each with the source numbers after it (none: empty list)."""
    sentences = []
    start = 0
    for match in _CITED_END.finditer(line):
        pieces = _SENTENCE_GAP.split(line[start : match.start()])
        for piece in pieces[:-1]:
            sentences.append((piece, []))
        numbers = []
        for marker in _MARKER.finditer(match[0]):
            for number in marker[1].split(","):
                numbers.append(int(number))
        sentences.append((pieces[-1] + match[0], numbers))
        start = match.end()
    if start < len(line):
        for piece in _SENTENCE_GAP.split(line[start:]):
            sentences.append((piece, []))
    return sentences


def _values_found(
    sentence: str, numbers: Sequence[int], question: str, sources: Sequence[Chunk]
) -> bool:
    """Whether ``sentence`` cites a source and each of its values is in one or in ``question``."""
    cited = []
    for number in numbers:
        if 1 <= number <= len(sources):
            cited.append(_THOUSANDS.sub("", _source_text(sources[number - 1])))
    if not cited:
        return False
    cited.append(_THOUSANDS.sub("", question))  # the answer may repeat it: "for a 100-foot lot"
    claim = _THOUSANDS.sub("", _MARKER.sub("", sentence))
    for value in _VALUE.findall(claim):
        # "30" is in "30 feet" and "30-inch", not in "300"; "1011.5" is not in "1011.5.2"
        written = re.compile(rf"(?<![\d.]){re.escape(value)}(?![\dA-Za-z]|[.:/-]\d)")
        found = False
        for text in cited:
            if written.search(text):
                found = True
                break
        if not found:
            return False
    return True


def _notes(cited: Sequence[Chunk]) -> list[str]:
    """The fixed notes for the cited chunks, each starting with the sources it is about."""
    notes = []
    for applies, note in _NOTES:
        markers = []
        for n, chunk in enumerate(cited, start=1):
            if applies(chunk):
                markers.append(f"[{n}]")
        if markers:
            notes.append(f"{', '.join(markers)}: {note}")
    return notes


def _is_advisory(chunk: Chunk) -> bool:
    return "advisory_nonbinding" in chunk.labels


def _is_not_accepted(chunk: Chunk) -> bool:
    return "not_accepted_by_state" in chunk.labels


def _is_accessibility(chunk: Chunk) -> bool:
    if chunk.group == "G12":
        return True
    return chunk.group == "G04" and bool(_ACCESSIBILITY_SECTION.match(chunk.section or ""))


def _is_residential(chunk: Chunk) -> bool:
    return chunk.group == "G05"


_NOTES = (
    (
        _is_advisory,
        "Advisory text from the U.S. Department of Justice. It explains the standard and is "
        "not binding.",
    ),
    (
        _is_not_accepted,
        "A San Francisco amendment that the California Building Standards Commission did not "
        "accept for filing on 2026-06-01. Under the Commission's letters a local amendment "
        "takes effect only once filed, so the state code text applies.",
    ),
    (
        _is_accessibility,
        "For accessibility, compare California Building Code Chapters 11A and 11B with the "
        "2010 ADA Standards and follow the stricter requirement.",
    ),
    (
        _is_residential,
        "The California Residential Code. San Francisco applies the Building Code instead.",
    ),
)


def _renumber(reply: str, sources: Sequence[Chunk]) -> tuple[str, list[str]]:
    """Renumber the cited sources in the order they are first cited and drop unknown numbers."""
    citations: list[str] = []

    def renumber(match: re.Match[str]) -> str:
        markers = []
        for number in match[1].split(","):
            index = int(number) - 1
            if 0 <= index < len(sources):
                chunk_id = sources[index].chunk_id
                if chunk_id not in citations:
                    citations.append(chunk_id)
                markers.append(f"[{citations.index(chunk_id) + 1}]")
        return "".join(markers)

    text = _MARKER.sub(renumber, reply)
    return text.strip(), citations


def _complete(messages: list[dict[str, str]]) -> str:
    """Send the messages to the model and return its reply."""
    from openai import OpenAI

    settings = load_settings()
    if settings.llm_base_url is None or settings.llm_model is None:
        raise RuntimeError("Set LLM_BASE_URL and LLM_MODEL in .env to the model endpoint")
    # no retry: a second wait would pass the page's limit
    client = OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=_TIMEOUT,
        max_retries=0,
    )
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=0,  # the same question gets the same answer, so evaluation can be rerun
        max_tokens=_MAX_TOKENS,
    )
    return response.choices[0].message.content or ""
