"""Token counting shared by all parsers.

Every parser counts with this one function, so the 1024-token split limit and the
``Chunk.tokens`` field mean the same thing for every format.
"""

from __future__ import annotations

from functools import cache


@cache
def _load_tokenizer():
    """Load here to avoid importing tokenizers at module import time and failing CI."""
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained("BAAI/bge-m3")


def count_tokens(text: str) -> int:
    """Return the number of tokens in ``text``, counted with the bge-m3 tokenizer.
    Special tokens such as ``<s>`` and ``</s>`` are not counted.
    """
    return len(_load_tokenizer().encode(text, add_special_tokens=False))
