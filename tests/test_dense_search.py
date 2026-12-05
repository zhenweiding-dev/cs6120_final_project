"""DenseRetriever's in-memory search against Qdrant's own search, with made-up vectors.

No model runs: ``encode`` is replaced by a lookup of fixed query vectors.
"""

import pytest

from sfcode.retrieval import dense
from sfcode.schema import Chunk, Citation

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")  # ml group; skipped in CI

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)
GROUPS = ["G01", "G02", "G03"]


def make_chunk(n):
    group = GROUPS[n % len(GROUPS)]
    return Chunk(
        chunk_id=f"{group}.1:{n}:0",
        group=group,
        file_id=f"{group}.1",
        source_path=f"in_use/{group}_sample/sample.pdf",
        doc_title="Sample Code",
        jurisdiction="CA",
        doc_type="code",
        version="2025",
        section=f"{n}.1",
        section_title="Title",
        heading_path=(),
        text="text",
        citation=CITATION,
        labels=(),
        tokens=1,
    )


@pytest.fixture
def index(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    chunks = [make_chunk(n) for n in range(300)]
    vectors = rng.normal(size=(len(chunks), 64)).astype(np.float32)  # not unit length
    vectors_file = tmp_path / "vectors.npz"
    np.savez(vectors_file, vectors=vectors, chunk_ids=np.array([c.chunk_id for c in chunks]))
    qdrant_path = tmp_path / "qdrant"
    dense.build_index(vectors_file, {c.chunk_id: c for c in chunks}, qdrant_path)

    queries = {f"q{n}": rng.normal(size=64).astype(np.float32) for n in range(5)}
    monkeypatch.setattr(dense, "encode", lambda texts: np.stack([queries[t] for t in texts]))
    return qdrant_path, queries


def _qdrant_search(qdrant_path, vector, k, groups):
    """What DenseRetriever.search returned before: Qdrant's query_points."""
    from qdrant_client import QdrantClient, models

    query_filter = None
    if groups is not None:
        match = models.MatchAny(any=list(groups))
        query_filter = models.Filter(must=[models.FieldCondition(key="group", match=match)])
    client = QdrantClient(path=str(qdrant_path))
    response = client.query_points(
        dense.COLLECTION, query=vector.tolist(), query_filter=query_filter, limit=k
    )
    client.close()
    return [(point.payload["chunk_id"], point.score) for point in response.points]


@pytest.mark.parametrize("groups", [None, ["G02"], ["G01", "G03"], ["G09"]])
@pytest.mark.parametrize("k", [1, 10, 50, 500])
def test_in_memory_search_matches_qdrant(index, groups, k):
    qdrant_path, queries = index
    expected = {
        name: _qdrant_search(qdrant_path, vector, k, groups) for name, vector in queries.items()
    }
    retriever = dense.DenseRetriever(qdrant_path)  # after the Qdrant client above is closed
    for name, want in expected.items():
        got = retriever.search(name, k, groups)
        assert [hit.chunk_id for hit in got] == [chunk_id for chunk_id, _ in want]
        assert [hit.score for hit in got] == pytest.approx([s for _, s in want], abs=1e-5)
