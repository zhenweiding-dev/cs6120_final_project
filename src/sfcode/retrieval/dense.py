"""Dense retrieval: bge-m3 vectors of the text ``index_text`` builds, searched in Qdrant.

Two steps, so the slow one can run on another machine:

1. ``embed``: turn every chunk into a vector and save the vectors with their chunk ids in
   one ``.npz`` file. Vectors made elsewhere are used by copying this file.
2. ``index``: load that file into a local Qdrant collection, which ``DenseRetriever`` reads.

Usage::

    uv run --env-file .env python -m sfcode.retrieval.dense embed
    uv run --env-file .env python -m sfcode.retrieval.dense index
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from sfcode.config import load_settings
from sfcode.retrieval.base import Hit, index_text
from sfcode.schema import Chunk, load_chunks

if TYPE_CHECKING:  # True only for type checkers, so numpy (ml group) is not imported in CI
    import numpy as np

MODEL_NAME = "BAAI/bge-m3"
# longest index_text is 1356 tokens with 1024-token chunks (892 with 512); longer is cut off
MAX_SEQ_LENGTH = 1536
COLLECTION = "chunks"


@cache
def _load_model():
    """Load here to avoid importing sentence-transformers at module import time and failing CI."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = MAX_SEQ_LENGTH  # the model allows 8192; ours never need that many
    return model


def encode(texts: list[str]) -> np.ndarray:
    """Return one 1024-d unit vector per text, as an array of shape ``(len(texts), 1024)``.

    The only place text becomes vectors, for chunks and queries alike, so query embedding
    can move to a remote service by changing just this function.
    """
    return _load_model().encode(texts)


def embed_chunks(chunks: Iterable[Chunk], vectors_file: Path) -> None:
    """Embed every chunk and save the vectors and their chunk ids together in one file.

    One ``.npz`` holds both arrays, so the ids can never be copied without their vectors.
    """
    import numpy as np

    chunks = list(chunks)  # read twice below, so a generator would run out
    vectors = encode([index_text(chunk) for chunk in chunks])
    chunk_ids = np.array([chunk.chunk_id for chunk in chunks])  # row i of vectors is chunk_ids[i]
    vectors_file.parent.mkdir(parents=True, exist_ok=True)
    # savez stores several named arrays in one file; strings are kept without pickle
    np.savez(vectors_file, vectors=vectors, chunk_ids=chunk_ids)


def load_vectors(vectors_file: Path) -> tuple[np.ndarray, list[str]]:
    """Read a file written by ``embed_chunks``: the vectors and the chunk id of each row."""
    import numpy as np

    with np.load(vectors_file) as data:  # an .npz opens like a dict of arrays
        return data["vectors"], data["chunk_ids"].tolist()  # tolist: numpy strings -> str


def build_index(vectors_file: Path, chunks: dict[str, Chunk], qdrant_path: Path) -> None:
    """Load the saved vectors into a new Qdrant collection, with ``chunk_id`` and ``group``.

    ``chunks`` must hold exactly the chunks in the file, so stale vectors fail here, not later.
    """
    from qdrant_client import QdrantClient, models

    vectors, chunk_ids = load_vectors(vectors_file)
    if set(chunk_ids) != set(chunks):
        raise ValueError(
            f"{vectors_file} does not match the chunks; rerun "
            "`uv run --env-file .env python -m sfcode.retrieval.dense embed`."
        )
    points = []
    for row, chunk_id in enumerate(chunk_ids):
        payload = {"chunk_id": chunk_id, "group": chunks[chunk_id].group}
        # Qdrant ids must be integers or UUIDs, so the row number is the id
        points.append(models.PointStruct(id=row, vector=vectors[row].tolist(), payload=payload))

    client = QdrantClient(path=str(qdrant_path))  # local mode: stored in a folder, no server
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)  # start over, so no old points stay behind
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
    )
    client.upload_points(COLLECTION, points)
    client.close()  # local mode locks the folder until the client is closed


class DenseRetriever:
    """Nearest-neighbor search over the chunk vectors of a Qdrant collection, in memory.

    Qdrant stores the vectors, but its local mode adds about 114 ms of Python work to every
    query (build/eval/ablation 2026-12-04). So the retriever reads all vectors once and each
    search is one matrix product: 23,009 x 1024 float32 is 94 MB, a few milliseconds per query.
    The scores are the same cosine similarities Qdrant returns, up to float rounding.
    """

    def __init__(self, qdrant_path: Path) -> None:
        """Read every vector, chunk id and group from the folder ``build_index`` wrote."""
        import numpy as np
        from qdrant_client import QdrantClient

        # only one client can open a local Qdrant folder at a time; this one closes at once
        client = QdrantClient(path=str(qdrant_path))
        vectors, ids, groups = [], [], []
        offset = None
        while True:  # scroll returns one page of points and where the next page starts
            points, offset = client.scroll(
                COLLECTION, limit=1024, offset=offset, with_vectors=True, with_payload=True
            )
            for point in points:
                vectors.append(point.vector)
                ids.append(point.payload["chunk_id"])
                groups.append(point.payload["group"])
            if offset is None:
                break
        client.close()
        matrix = np.array(vectors, dtype=np.float32)
        # unit rows, so a dot product is the cosine similarity (Qdrant stores them normalized)
        self._vectors = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self._ids = ids
        self._groups = np.array(groups)

    def search(self, query: str, k: int, groups: Sequence[str] | None = None) -> list[Hit]:
        """Return up to ``k`` hits for ``query``, best first, from chunks in ``groups``."""
        import numpy as np

        vector = np.asarray(encode([query])[0], dtype=np.float32)  # encode takes a list
        scores = self._vectors @ (vector / np.linalg.norm(vector))  # cosine similarities
        rows = np.arange(len(self._ids))
        if groups is not None:
            rows = rows[np.isin(self._groups, list(groups))]
        k = min(k, len(rows))
        if k <= 0:
            return []
        top = rows[np.argpartition(-scores[rows], k - 1)[:k]]  # the k best, in no order
        top = top[np.argsort(-scores[top], kind="stable")]
        return [Hit(self._ids[row], float(scores[row])) for row in top]


def main(argv: list[str] | None = None) -> None:
    """Run one step on the chunks in ``CHUNKS_DIR``; the outputs go next to it, in ``build/``."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.retrieval.dense")
    parser.add_argument("step", choices=["embed", "index"])
    args = parser.parse_args(argv)  # argv=None makes argparse read sys.argv[1:]

    settings = load_settings()
    build_dir = settings.chunks_dir.parent  # ./build/chunks -> ./build
    vectors_file = build_dir / "vectors" / "bge-m3.npz"
    qdrant_path = build_dir / "qdrant"
    chunks = load_chunks(settings.chunks_dir)
    if args.step == "embed":
        embed_chunks(chunks.values(), vectors_file)
        print(f"Saved {len(chunks)} vectors to {vectors_file}")
    else:
        build_index(vectors_file, chunks, qdrant_path)
        print(f"Indexed {len(chunks)} vectors from {vectors_file} into {qdrant_path}")


if __name__ == "__main__":
    main()
