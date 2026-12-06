"""Offline tests for common.py: paths, settings, members, chunks and the graph connection."""

import json

import pytest

import common
from common import Member, fail, load_members, load_settings, read_chunks


@pytest.fixture
def no_env(tmp_path, monkeypatch):
    """No .env file and none of the settings' variables in the environment."""
    monkeypatch.setattr(common, "ENV_PATH", tmp_path / "missing.env")
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "MEMGRAPH_URL", "WIKI_CONTACT"):
        # setenv first so monkeypatch records the original state and also undoes
        # anything load_dotenv puts into os.environ during the test.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return tmp_path


def test_paths_live_under_the_graph_rag_folder():
    assert common.ROOT.name == "graph-rag"
    assert common.DATA == common.ROOT / "data"
    assert common.WIKI_DIR == common.DATA / "wiki"
    assert common.CHUNKS_FILE == common.DATA / "chunks.jsonl"
    assert common.EXTRACTED_DIR == common.DATA / "extracted"
    assert common.GRAPH_FILE == common.DATA / "graph.json"
    assert common.INDEX_FILE == common.DATA / "index.npz"
    assert common.COMPARE_FILE == common.DATA / "compare.md"
    assert common.ENV_PATH == common.ROOT.parent / ".env"


def test_models():
    assert common.DEFAULT_MODEL == "gpt-5.4-mini"
    assert common.EMBED_MODEL == "text-embedding-3-small"


def test_env_wins_over_dotenv(no_env, monkeypatch):
    env_file = no_env / ".env"
    env_file.write_text("OPENAI_API_KEY=from-file\nWIKI_CONTACT=file-contact\n")
    monkeypatch.setattr(common, "ENV_PATH", env_file)
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    settings = load_settings()
    assert settings.openai_api_key == "from-env"
    assert settings.wiki_contact == "file-contact"  # not in the environment, so .env fills it


def test_defaults_and_key_hidden_from_repr(no_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    settings = load_settings()
    assert settings.openai_model == "gpt-5.4-mini"
    assert settings.memgraph_url == "bolt://localhost:7687"
    assert settings.wiki_contact is None
    assert "sk-secret" not in repr(settings)


def test_overrides_from_environment(no_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_MODEL", "other-model")
    monkeypatch.setenv("MEMGRAPH_URL", "bolt://graph:7687")
    monkeypatch.setenv("WIKI_CONTACT", "someone")
    settings = load_settings()
    assert (settings.openai_model, settings.memgraph_url, settings.wiki_contact) == (
        "other-model",
        "bolt://graph:7687",
        "someone",
    )


def test_missing_key_exits_naming_it(no_env, capsys):
    with pytest.raises(SystemExit) as exc:
        load_settings()
    assert exc.value.code == 1
    assert capsys.readouterr().out.strip() == "[error] missing in the environment or .env: OPENAI_API_KEY"


def test_key_not_needed(no_env):
    settings = load_settings(need_openai=False)
    assert settings.openai_api_key == ""


def test_fail_prints_and_exits_1(capsys):
    with pytest.raises(SystemExit) as exc:
        fail("something is wrong")
    assert exc.value.code == 1
    assert capsys.readouterr().out == "[error] something is wrong\n"


def test_load_members_in_file_order_with_limit():
    members = load_members()
    assert len(members) == 650
    assert all(isinstance(m, Member) for m in members)
    first = members[0]
    assert (first.id, first.name, first.wikipedia) == (39, "John Whittingdale", "John Whittingdale")
    assert isinstance(first.born, str)
    assert [m.id for m in load_members(limit=3)] == [m.id for m in members[:3]]


def test_read_chunks(tmp_path, monkeypatch):
    path = tmp_path / "chunks.jsonl"
    rows = [{"id": "39:0", "member_id": 39, "name": "John Whittingdale", "text": "a"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(common, "CHUNKS_FILE", path)
    assert read_chunks() == rows


def test_read_chunks_missing_names_stage_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(common, "CHUNKS_FILE", tmp_path / "chunks.jsonl")
    with pytest.raises(SystemExit):
        read_chunks()
    out = capsys.readouterr().out
    assert out.startswith("[error]") and "stage2_chunk.py" in out


def test_connect_graph_unreachable_fails(no_env, monkeypatch, capsys):
    class Unreachable:
        def __init__(self, **kwargs):
            pass

        def query(self, cypher, params=None):
            raise OSError("connection refused")

    monkeypatch.setattr(common, "MemgraphLangChain", Unreachable)
    settings = load_settings(need_openai=False)
    with pytest.raises(SystemExit) as exc:
        common.connect_graph(settings)
    assert exc.value.code == 1
    assert capsys.readouterr().out.strip() == (
        "[error] Memgraph is not reachable at bolt://localhost:7687: run `docker compose up -d` in graph-rag/"
    )


def test_connect_graph_returns_the_connection(no_env, monkeypatch):
    seen = {}

    class Fine:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def query(self, cypher, params=None):
            return [{"ok": 1}]

    monkeypatch.setattr(common, "MemgraphLangChain", Fine)
    graph = common.connect_graph(load_settings(need_openai=False))
    assert isinstance(graph, Fine)
    assert seen == {"url": "bolt://localhost:7687", "username": "", "password": ""}
