"""Answer one question from its retrieved chunks, citing the chunks after each sentence.

The model sees the chunks numbered ``[1]`` to ``[K]`` and cites those numbers; the code
renumbers the cited ones ``[1]``, ``[2]`` ... in the order they are first cited.
Each question is answered on its own; earlier questions are not sent.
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
If the sources do not answer the question, reply with only: {NO_ANSWER}"""

# "[3]", or "[1, 3]" when the model puts several numbers in one bracket
_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def answer(question: str, retriever: Retriever, chunks: Mapping[str, Chunk]) -> dict[str, Any]:
    """Answer ``question``: ``{"answer": "...[1]...", "citations": [chunk_id, ...], "refused"}``."""
    hits = retriever.search(question, K)
    if not hits:
        return _refused()
    sources = []
    for hit in hits:
        sources.append(chunks[hit.chunk_id])

    reply = _complete(_messages(question, sources))
    if NO_ANSWER in reply:
        return _refused()
    text, citations = _renumber(reply, sources)
    if not citations:
        return _refused()
    return {"answer": text, "citations": citations, "refused": False}


def _refused() -> dict[str, Any]:
    return {"answer": REFUSAL, "citations": [], "refused": True}


def _messages(question: str, sources: Sequence[Chunk]) -> list[dict[str, str]]:
    """The model's instructions, then the numbered chunks and the question."""
    parts = []
    for n, chunk in enumerate(sources, start=1):
        title = index_text(chunk).split("\n", 1)[0]  # doc_title > heading_path > section title
        parts.append(f"[{n}] {title} ({chunk.version}; {chunk.chunk_id})\n{chunk.text}")
    content = "Sources:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"
    return [
        {"role": "system", "content": _INSTRUCTIONS},
        {"role": "user", "content": content},
    ]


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
