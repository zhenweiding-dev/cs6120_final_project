"""Tests for the API: a few hand-made chunks, and the real chunks when they are built.

Every test passes the placeholder (or a stand-in) as the answer function, so none calls a model.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import APITimeoutError

from sfcode.api import app as api_app
from sfcode.api.app import create_app, default_retriever, placeholder_answer
from sfcode.config import load_settings
from sfcode.eval.retrieval import _make_retriever
from sfcode.retrieval import dense
from sfcode.schema import Chunk, Citation, load_chunks


def make_chunk(chunk_id, text):
    return Chunk(
        chunk_id=chunk_id,
        group="G13",
        file_id="G13.3",
        source_path="in_use/G13_sample/sample.md",
        doc_title="Information Sheet S-01: Sample Sheet",
        jurisdiction="SF",
        doc_type="interpretation",
        version="2026",
        section=None,
        section_title=None,
        heading_path=("Scope",),
        text=text,
        citation=Citation(url="https://example.org/s-01.pdf#page=1", pdf_page=1, printed_page="1"),
        labels=(),
        tokens=len(text.split()),
    )


CHUNKS = {
    chunk.chunk_id: chunk
    for chunk in [
        make_chunk("G13.3:S-01:0", "Washers may be replaced in the same place."),
        make_chunk("G13.3:S-01:1", "Signs need a separate permit."),
        make_chunk("G13.3:S-01:2", "Ramps shall have handrails."),
        make_chunk("G13.3:S-01:3", "Doors shall open easily."),
    ]
}


def client(**kwargs):
    """Return a test client over CHUNKS that answers with the placeholder."""
    return TestClient(create_app(CHUNKS, generate=placeholder_answer, **kwargs))


def test_reply_has_the_fields_and_the_cited_chunks_in_order():
    data = client().post("/ask", json={"question": "washers"}).json()
    assert data["refused"] is False
    assert data["notes"] == []  # the placeholder gives no notes
    assert data["citations"] == ["G13.3:S-01:0"]
    assert "[1]" in data["answer"]
    assert [source["chunk_id"] for source in data["sources"]] == data["citations"]


def test_question_with_no_matching_word_is_refused():
    data = client().post("/ask", json={"question": "zzz"}).json()
    # answer text is left out: answer generation explains a refusal in a sentence
    assert (data["refused"], data["citations"], data["sources"]) == (True, [], [])


def test_feedback_is_appended_to_the_file(tmp_path):
    api = client(feedback_file=tmp_path / "feedback.jsonl")
    report = {"question": "q", "answer": "a [1]", "citations": ["G13.3:S-01:0"], "refused": False}
    assert api.post("/feedback", json=report | {"comment": "Wrong sheet."}).status_code == 200
    assert api.post("/feedback", json=report | {"comment": ""}).status_code == 422
    lines = (tmp_path / "feedback.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["comment"] == "Wrong sheet."


def test_model_timeout_gives_504_and_a_message():
    def slow(question, retriever, chunks):
        """Fail the way the model client does when the model takes too long."""
        raise APITimeoutError(request=httpx2.Request("POST", "http://model/v1"))

    response = TestClient(create_app(CHUNKS, generate=slow)).post("/ask", json={"question": "q"})
    assert response.status_code == 504
    assert "too long" in response.json()["detail"]


@pytest.mark.parametrize("limit", [1, 2])
def test_questions_asked_at_once_take_turns(monkeypatch, limit):
    monkeypatch.setenv("MAX_CONCURRENT_QUESTIONS", str(limit))
    running = most = 0

    def counting(question, retriever, chunks):
        """Stand-in answer function that records the most answers being written at once."""
        nonlocal running, most  # nonlocal: change the test's variables, not new local ones
        running += 1
        most = max(most, running)
        time.sleep(0.2)  # long enough for the other requests to arrive meanwhile
        running -= 1
        return {"answer": "", "citations": [], "refused": True}

    api = TestClient(create_app(CHUNKS, generate=counting))
    with ThreadPoolExecutor(max_workers=4) as pool:  # four readers ask at the same moment
        codes = list(pool.map(lambda q: api.post("/ask", json={"question": q}).status_code, "abcd"))
    assert codes == [200] * 4
    assert most == limit


def test_question_that_waits_too_long_for_a_turn_gets_503(monkeypatch):
    monkeypatch.delenv("MAX_CONCURRENT_QUESTIONS", raising=False)  # one at a time
    monkeypatch.setattr(api_app, "WAIT", 0.1)

    def slow(question, retriever, chunks):
        """Stand-in answer function that keeps its turn longer than the other question waits."""
        time.sleep(0.5)
        return {"answer": "", "citations": [], "refused": True}

    api = TestClient(create_app(CHUNKS, generate=slow))
    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = sorted(pool.map(lambda q: api.post("/ask", json={"question": q}).status_code, "ab"))
    assert codes == [200, 503]


def test_out_of_gpu_memory_gives_503_and_the_next_question_works(monkeypatch):
    monkeypatch.delenv("MAX_CONCURRENT_QUESTIONS", raising=False)  # one at a time
    asked = []

    def runs_out_once(question, retriever, chunks):
        """Stand-in answer function that runs out of GPU memory on the first question only."""
        asked.append(question)
        if len(asked) == 1:
            raise api_app.OutOfMemoryError("CUDA out of memory")
        return placeholder_answer(question, retriever, chunks)

    api = TestClient(create_app(CHUNKS, generate=runs_out_once))
    first = api.post("/ask", json={"question": "washers"})
    assert first.status_code == 503
    assert "memory" in first.json()["detail"]
    # the failed question gave its turn back, so the next one does not wait
    assert api.post("/ask", json={"question": "washers"}).status_code == 200


def test_api_does_not_start_without_the_vector_index(tmp_path, caplog):
    with pytest.raises(SystemExit):
        default_retriever(CHUNKS, tmp_path / "qdrant")
    assert "dense index" in caplog.text  # the log says how to build it


def test_retrieval_is_the_evaluated_one_with_and_without_a_gpu(monkeypatch, tmp_path):
    (tmp_path / "qdrant").mkdir()
    # stand-in for the vectors: returns the folder it is given, so no ml group or real index
    monkeypatch.setattr(dense, "DenseRetriever", lambda path: path)
    monkeypatch.setattr(api_app, "has_gpu", lambda: True)
    system = default_retriever(CHUNKS, tmp_path / "qdrant")
    evaluated = _make_retriever("dense-rerank-fusion", CHUNKS, tmp_path)
    # vars: an object's attributes, so the base, scorer, weight and depth must all match
    assert (type(system), vars(system)) == (type(evaluated), vars(evaluated))
    monkeypatch.setattr(api_app, "has_gpu", lambda: False)
    no_gpu = default_retriever(CHUNKS, tmp_path / "qdrant")
    assert no_gpu == _make_retriever("dense", CHUNKS, tmp_path)  # the stand-in, not wrapped


def test_real_chunks():
    chunks_dir = load_settings().chunks_dir
    if not chunks_dir.is_dir():
        pytest.skip(f"no chunks at {chunks_dir}")
    # chunks passed in get BM25, so the test needs neither the vector index nor a model
    app = create_app(load_chunks(chunks_dir), generate=placeholder_answer)
    data = TestClient(app).post("/ask", json={"question": "permit"}).json()
    assert 1 <= len(data["citations"]) <= 5  # a model cites only the chunks it uses
    assert [source["chunk_id"] for source in data["sources"]] == data["citations"]
