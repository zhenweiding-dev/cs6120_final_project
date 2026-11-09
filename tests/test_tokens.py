import pytest

from sfcode.ingest.tokens import count_tokens


def test_count_tokens():
    pytest.importorskip("tokenizers")
    try:
        n = count_tokens("Exit access doors shall be readily openable.")
    except OSError:
        pytest.skip("bge-m3 tokenizer could not be downloaded")
    assert n == 12
    assert count_tokens("") == 0
