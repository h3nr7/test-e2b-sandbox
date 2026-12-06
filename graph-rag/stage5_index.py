"""Stage 5: embed every chunk for plain search (the baseline the graph is compared with).

Reads `data/chunks.jsonl` (from stage 2) and writes `data/index.npz`, two
numpy arrays in the same order: `ids` (chunk ids) and `vectors` (float32,
one unit-length row per chunk). Each chunk is embedded as
"<MP name>\n\n<chunk text>" with `text-embedding-3-small`, 100 chunks per
request. The index is rewritten whole on every run. No vector database:
with a few thousand rows, a numpy dot product is search enough.

    uv run stage5_index.py
"""

from __future__ import annotations

import numpy as np
from langchain_openai import OpenAIEmbeddings

from common import EMBED_MODEL, INDEX_FILE, fail, load_settings, read_chunks

BATCH = 100  # chunks per embedding request


def embed_chunks(embedder, chunks: list[dict], batch: int = BATCH) -> np.ndarray:
    """Embed each chunk's name and text, `batch` at a time; one unit-length row per chunk."""
    texts = [f"{c['name']}\n\n{c['text']}" for c in chunks]
    rows: list[list[float]] = []
    for start in range(0, len(texts), batch):
        rows.extend(embedder.embed_documents(texts[start : start + batch]))
        print(f"  embedded {len(rows)}/{len(texts)} chunks", flush=True)
    vectors = np.array(rows, dtype=np.float32)
    # Unit length, so a dot product with a unit question vector is the cosine similarity.
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def main() -> None:
    chunks = read_chunks()  # stops naming stage 2 if it has not run
    if not chunks:
        fail("data/chunks.jsonl is empty: run `uv run stage2_chunk.py` after fetching articles")
    settings = load_settings()
    embedder = OpenAIEmbeddings(model=EMBED_MODEL, api_key=settings.openai_api_key)

    vectors = embed_chunks(embedder, chunks)
    np.savez(INDEX_FILE, ids=np.array([c["id"] for c in chunks]), vectors=vectors)
    print(f"{len(chunks)} chunks embedded -> data/{INDEX_FILE.name}, vector size {vectors.shape[1]}")


if __name__ == "__main__":
    main()
