"""Tests for dense retrieval with the real bge-m3 model; skipped without the ml group."""

import pytest

from sfcode.retrieval.dense import DenseRetriever, build_index, embed_chunks, load_vectors
from sfcode.schema import Chunk, Citation

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)


def make_chunk(chunk_id, section, title, text, group="G12"):
    """Build a minimal chunk; only the fields index_text reads differ between chunks."""
    return Chunk(
        chunk_id=chunk_id,
        group=group,
        file_id=f"{group}.1",
        source_path=f"in_use/{group}_sample/sample.pdf",
        doc_title="Sample Code",
        jurisdiction="US",
        doc_type="code",
        version="2010",
        section=section,
        section_title=title,
        heading_path=(),
        text=text,
        citation=CITATION,
        labels=(),
        tokens=len(text.split()),
    )


CHUNKS = [
    make_chunk("G12.1:404.2.3:0", "404.2.3", "Clear Width", "Door openings shall be 32 in. wide."),
    make_chunk("G12.1:405.2:0", "405.2", "Slope", "Ramp runs shall not be steeper than 1:12."),
    make_chunk("G12.1:502.2:0", "502.2", "Vehicle Spaces", "Car spaces shall be 96 in. wide."),
    make_chunk("G13.1:R-1:0", "R-1", "Alarms", "Smoke alarms go in every bedroom.", group="G13"),
]


# scope="module": embed once for all tests; tmp_path_factory makes folders that live that long
@pytest.fixture(scope="module")
def vectors_file(tmp_path_factory):
    pytest.importorskip("sentence_transformers")  # skip when the ml group is not installed (CI)
    pytest.importorskip("qdrant_client")
    path = tmp_path_factory.mktemp("vectors") / "bge-m3.npz"
    embed_chunks(CHUNKS, path)
    return path


@pytest.fixture(scope="module")
def retriever(vectors_file, tmp_path_factory):
    qdrant_path = tmp_path_factory.mktemp("qdrant")
    build_index(vectors_file, {chunk.chunk_id: chunk for chunk in CHUNKS}, qdrant_path)
    return DenseRetriever(qdrant_path)


def test_vectors_file_keeps_ids_in_order(vectors_file):
    vectors, chunk_ids = load_vectors(vectors_file)
    assert vectors.shape == (4, 1024)
    assert chunk_ids == ["G12.1:404.2.3:0", "G12.1:405.2:0", "G12.1:502.2:0", "G13.1:R-1:0"]


def test_paraphrased_query_finds_the_chunk(retriever):
    assert retriever.search("how steep can a ramp be", k=1)[0].chunk_id == "G12.1:405.2:0"
    assert retriever.search("width of a doorway", k=1)[0].chunk_id == "G12.1:404.2.3:0"


def test_groups_limit_the_hits(retriever):
    assert retriever.search("smoke detector in a bedroom", k=1)[0].chunk_id == "G13.1:R-1:0"
    hits = retriever.search("smoke detector in a bedroom", k=10, groups=["G12"])
    # the G13 chunk is the best match, but the filter leaves only the three G12 chunks
    assert len(hits) == 3 and all(hit.chunk_id.startswith("G12") for hit in hits)


def test_stale_vectors_are_rejected(vectors_file, tmp_path):
    # the file holds four chunks but only one is passed, as after chunks are rebuilt
    with pytest.raises(ValueError, match="does not match the chunks"):
        build_index(vectors_file, {CHUNKS[0].chunk_id: CHUNKS[0]}, tmp_path)
