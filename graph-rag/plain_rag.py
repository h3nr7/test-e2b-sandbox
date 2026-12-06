"""Plain search: answer a question from the most similar chunks (the baseline for the graph).

Reads `data/index.npz` (from stage 5) and `data/chunks.jsonl` (from stage 2).
Writes nothing. The question is embedded, the 8 chunks with the highest
cosine similarity are taken, and one model call answers from those passages
only. This is ordinary embeddings RAG: no graph, no tools.

    uv run plain_rag.py "Where did John Whittingdale study?"
"""

from __future__ import annotations

import argparse

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from common import EMBED_MODEL, INDEX_FILE, Settings, fail, load_settings, read_chunks

K = 8  # passages per question

SYSTEM_PROMPT = """\
You answer questions about UK MPs using only the passages you are given. \
They are parts of Wikipedia articles, each headed by its chunk id in brackets \
and the MP the article is about.

- Use only what the passages say. Do not add anything from your own knowledge.
- If the passages do not hold the answer, say plainly that they do not. Do not guess.
- Keep the answer short, and cite the chunk ids you used, e.g. [39:0]."""


def search(question_vector, ids, vectors, k: int = K) -> list[tuple[str, float]]:
    """The `k` rows of `vectors` most similar to the question, best first, as (id, cosine score).

    `vectors` rows are unit length (stage 5 makes them so); the question is
    normalised here, so each dot product is a cosine similarity.
    """
    question = np.asarray(question_vector, dtype=np.float32)
    scores = vectors @ (question / np.linalg.norm(question))
    best = np.argsort(-scores, kind="stable")[:k]
    return [(str(ids[i]), float(scores[i])) for i in best]


def build_prompt(question: str, hits: list[dict]) -> str:
    """The user message: each passage headed by its chunk id and MP name, then the question."""
    passages = "\n\n".join(f"[{h['id']}] {h['name']}\n{h['text']}" for h in hits)
    return f"Passages:\n\n{passages}\n\nQuestion: {question}"


class PlainRag:
    """Embeddings search over the chunks plus one model call. Load once, ask many times."""

    def __init__(self, settings: Settings):
        if not INDEX_FILE.exists():
            fail(f"no data/{INDEX_FILE.name}: run `uv run stage5_index.py` first")
        index = np.load(INDEX_FILE)
        self.ids, self.vectors = index["ids"], index["vectors"]
        self.chunks = {c["id"]: c for c in read_chunks()}
        if any(str(i) not in self.chunks for i in self.ids):
            fail("data/index.npz does not match data/chunks.jsonl: run `uv run stage5_index.py` again")
        self.embedder = OpenAIEmbeddings(model=EMBED_MODEL, api_key=settings.openai_api_key)
        self.model = ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key, temperature=0)

    def answer(self, question: str) -> tuple[str, list[dict]]:
        """Answer from the top passages; returns the answer and the hits `{"id", "name", "score", "text"}`."""
        question_vector = self.embedder.embed_query(question)
        hits = []
        for chunk_id, score in search(question_vector, self.ids, self.vectors):
            chunk = self.chunks[chunk_id]
            hits.append({"id": chunk_id, "name": chunk["name"], "score": score, "text": chunk["text"]})
        reply = self.model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(build_prompt(question, hits))])
        return reply.text, hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question with plain embeddings search.")
    parser.add_argument("question")
    question = parser.parse_args().question

    settings = load_settings()
    answer, hits = PlainRag(settings).answer(question)
    print(f"[hits] {len(hits)} passages")
    for hit in hits:
        print(f"  {hit['id']:<8} {hit['score']:.3f}  {hit['name']}")
    print(f"[plain] {answer}")


if __name__ == "__main__":
    main()
