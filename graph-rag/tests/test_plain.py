"""Offline tests for stage5_index.py and plain_rag.py: nearest-chunk search, building the index, answering.

The embedder and the chat model are replaced by stubs, so nothing here needs
a key or the network.
"""

import json
import sys

import numpy as np
import pytest
from langchain_core.messages import AIMessage

import common
import plain_rag
import stage5_index
from common import Settings
from plain_rag import PlainRag, search

CHUNKS = [
    {"id": "1:0", "member_id": 1, "name": "Ann Example", "text": "Ann studied at Leeds."},
    {"id": "1:1", "member_id": 1, "name": "Ann Example", "text": "Ann was a councillor."},
    {"id": "2:0", "member_id": 2, "name": "Bob Sample", "text": "Bob worked at a bank."},
]


class FakeEmbedder:
    """Stands in for OpenAIEmbeddings: records what it was asked to embed."""

    def __init__(self, query_vector=(1.0, 0.0, 0.0)):
        self.document_calls: list[list[str]] = []
        self.queries: list[str] = []
        self.query_vector = list(query_vector)

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [[3.0, 4.0, 0.0] for _ in texts]  # length 5, so normalising shows

    def embed_query(self, text):
        self.queries.append(text)
        return self.query_vector


class FakeModel:
    """Stands in for ChatOpenAI: records the messages and returns a fixed reply."""

    def __init__(self, reply="Ann studied at Leeds [1:0]."):
        self.calls: list[list] = []
        self.reply = reply

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.reply)


@pytest.fixture
def chunks_file(tmp_path, monkeypatch):
    path = tmp_path / "chunks.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in CHUNKS))
    monkeypatch.setattr(common, "CHUNKS_FILE", path)  # read_chunks() looks here
    return path


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    """A three-row index: one unit vector per chunk, along the x, y and z axes."""
    path = tmp_path / "index.npz"
    np.savez(path, ids=np.array([c["id"] for c in CHUNKS]), vectors=np.eye(3, dtype=np.float32))
    monkeypatch.setattr(plain_rag, "INDEX_FILE", path)
    return path


# --- search -------------------------------------------------------------------


def test_search_returns_the_nearest_vectors_in_order_with_their_scores():
    ids = np.array(["a", "b", "c", "d"])
    vectors = np.array([[1, 0], [0, 1], [-1, 0], [0.6, 0.8]], dtype=np.float32)
    hits = search(np.array([2.0, 0.0]), ids, vectors, k=3)  # length 2: cosine, not dot product
    assert [hit_id for hit_id, _ in hits] == ["a", "d", "b"]
    assert [score for _, score in hits] == pytest.approx([1.0, 0.6, 0.0])
    assert all(isinstance(hit_id, str) and isinstance(score, float) for hit_id, score in hits)


def test_search_takes_8_by_default_and_copes_with_fewer_rows():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(20, 5)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = np.array([f"{n}:0" for n in range(20)])
    hits = search(vectors[7], ids, vectors)
    assert len(hits) == 8
    assert hits[0] == ("7:0", pytest.approx(1.0))
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
    assert len(search(vectors[0], ids[:3], vectors[:3])) == 3


# --- stage 5 ------------------------------------------------------------------


def test_embed_chunks_sends_name_and_text_in_batches_and_returns_unit_rows():
    embedder = FakeEmbedder()
    chunks = [{"id": f"1:{n}", "name": "Ann Example", "text": f"text {n}"} for n in range(250)]
    vectors = stage5_index.embed_chunks(embedder, chunks)
    assert [len(call) for call in embedder.document_calls] == [100, 100, 50]
    assert embedder.document_calls[0][0] == "Ann Example\n\ntext 0"
    assert vectors.shape == (250, 3) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], [0.6, 0.8, 0.0])


def test_stage5_writes_one_unit_row_per_chunk(chunks_file, tmp_path, monkeypatch, capsys):
    embedder = FakeEmbedder()
    made_with = {}

    def fake_embeddings(**kwargs):
        made_with.update(kwargs)
        return embedder

    out = tmp_path / "index.npz"
    monkeypatch.setattr(stage5_index, "INDEX_FILE", out)
    monkeypatch.setattr(stage5_index, "OpenAIEmbeddings", fake_embeddings)
    monkeypatch.setattr(stage5_index, "load_settings", lambda: Settings(openai_api_key="test"))

    stage5_index.main()
    index = np.load(out)
    assert list(index["ids"]) == ["1:0", "1:1", "2:0"]
    assert index["vectors"].shape == (3, 3)
    assert np.allclose(np.linalg.norm(index["vectors"], axis=1), 1.0)
    assert made_with["model"] == common.EMBED_MODEL
    printed = capsys.readouterr().out
    assert "3 chunks" in printed and "size 3" in printed


def test_stage5_without_chunks_names_stage_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(common, "CHUNKS_FILE", tmp_path / "missing.jsonl")
    monkeypatch.setattr(stage5_index, "INDEX_FILE", tmp_path / "index.npz")
    with pytest.raises(SystemExit) as exc:
        stage5_index.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("[error]") and "stage2_chunk.py" in out
    assert not (tmp_path / "index.npz").exists()


# --- PlainRag -----------------------------------------------------------------


@pytest.fixture
def stubs(monkeypatch):
    """Replace the OpenAI classes in plain_rag with stubs; returns them and what they were built with."""
    embedder, model, made_with = FakeEmbedder(query_vector=(0.9, 0.3, 0.1)), FakeModel(), {}

    def fake_embeddings(**kwargs):
        made_with["embeddings"] = kwargs
        return embedder

    def fake_chat(**kwargs):
        made_with["chat"] = kwargs
        return model

    monkeypatch.setattr(plain_rag, "OpenAIEmbeddings", fake_embeddings)
    monkeypatch.setattr(plain_rag, "ChatOpenAI", fake_chat)
    return embedder, model, made_with


def test_answer_returns_the_reply_and_the_hits(chunks_file, index_file, stubs):
    embedder, model, made_with = stubs
    rag = PlainRag(Settings(openai_api_key="test", openai_model="some-model"))
    answer, hits = rag.answer("Where did Ann study?")

    assert answer == "Ann studied at Leeds [1:0]."
    assert embedder.queries == ["Where did Ann study?"]
    assert [h["id"] for h in hits] == ["1:0", "1:1", "2:0"]
    assert set(hits[0]) == {"id", "name", "score", "text"}
    assert hits[0]["name"] == "Ann Example" and hits[0]["text"] == "Ann studied at Leeds."
    assert hits[0]["score"] > hits[1]["score"] > hits[2]["score"]
    assert made_with["chat"]["model"] == "some-model"
    assert made_with["embeddings"]["model"] == common.EMBED_MODEL


def test_the_prompt_gives_each_passage_with_its_id_and_name_and_asks_for_honesty(chunks_file, index_file, stubs):
    _, model, _ = stubs
    PlainRag(Settings(openai_api_key="test")).answer("Where did Ann study?")

    assert len(model.calls) == 1  # one model call per question
    prompt = "\n".join(m.content for m in model.calls[0])
    assert "[1:0] Ann Example\nAnn studied at Leeds." in prompt
    assert "[2:0] Bob Sample\nBob worked at a bank." in prompt
    assert "Where did Ann study?" in prompt
    assert "only" in prompt.lower() and "do not" in prompt.lower()


def test_the_index_and_chunks_are_loaded_once(chunks_file, index_file, stubs):
    rag = PlainRag(Settings(openai_api_key="test"))
    chunks_file.unlink()
    index_file.unlink()
    rag.answer("one?")
    rag.answer("two?")  # still works: nothing is read per question


def test_without_an_index_it_names_stage_5(chunks_file, tmp_path, monkeypatch, stubs, capsys):
    monkeypatch.setattr(plain_rag, "INDEX_FILE", tmp_path / "missing.npz")
    with pytest.raises(SystemExit) as exc:
        PlainRag(Settings(openai_api_key="test"))
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("[error]") and "stage5_index.py" in out


def test_an_index_older_than_the_chunks_is_reported(chunks_file, index_file, stubs, capsys):
    chunks_file.write_text(json.dumps(CHUNKS[0]) + "\n")  # chunks rebuilt since the index
    with pytest.raises(SystemExit):
        PlainRag(Settings(openai_api_key="test"))
    assert "stage5_index.py" in capsys.readouterr().out


def test_main_prints_the_hits_then_the_answer(chunks_file, index_file, stubs, monkeypatch, capsys):
    monkeypatch.setattr(plain_rag, "load_settings", lambda: Settings(openai_api_key="test"))
    monkeypatch.setattr(sys, "argv", ["plain_rag.py", "Where did Ann study?"])
    plain_rag.main()
    out = capsys.readouterr().out
    assert out.index("1:0") < out.index("2:0") < out.index("Ann studied at Leeds [1:0].")
    assert "Ann Example" in out and "Bob Sample" in out
