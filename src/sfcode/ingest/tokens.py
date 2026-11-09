"""Token counting shared by all parsers.

Every parser counts with this one function, so the 512-token split limit and the
``Chunk.tokens`` field mean the same thing for every format.
"""

from __future__ import annotations


def count_tokens(text: str) -> int:
    """Return the number of tokens in ``text``, counted with the bge-m3 tokenizer."""
    raise NotImplementedError
