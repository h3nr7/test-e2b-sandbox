"""Offline tests for stage3_extract.py: the transformer settings, the saved record, and the run (with a stub transformer)."""

import asyncio
import json

import pytest
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_core.documents import Document

import stage3_extract
from common import Settings
from stage3_extract import INSTRUCTIONS, build_transformer, to_document, to_record


def rel(source, rel_type, target, target_type, **properties):
    return Relationship(
        source=Node(id=source, type="Person"),
        target=Node(id=target, type=target_type),
        type=rel_type,
        properties=properties,
    )


def graph_doc(*relationships):
    return GraphDocument(nodes=[], relationships=list(relationships), source=Document(page_content="text"))


def test_build_transformer_is_limited_to_the_fixed_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # constructing the client makes no call
    transformer = build_transformer("gpt-5.4-mini")
    assert transformer.allowed_nodes == ["Person", "PlaceOfStudy", "Employer", "LocalCouncil", "Post"]
    assert transformer.allowed_relationships == [
        ("Person", "STUDIED_AT", "PlaceOfStudy"),
        ("Person", "WORKED_AT", "Employer"),
        ("Person", "COUNCILLOR_ON", "LocalCouncil"),
        ("Person", "HELD_POST", "Post"),
    ]
    assert transformer.strict_mode is True


def test_instructions_keep_councillor_on_for_local_councils():
    assert "COUNCILLOR_ON is only for an elected seat on a local government council" in INSTRUCTIONS
    assert "the Privy Council, the Cabinet, the House of Commons or a constituency" in INSTRUCTIONS
    assert "A seat on a select committee is a HELD_POST." in INSTRUCTIONS
    assert "An honour, medal or award is not a Post." in INSTRUCTIONS
    assert "A parliamentary committee is not a Council." not in " ".join(INSTRUCTIONS.split())


def test_to_document_puts_the_name_first():
    doc = to_document({"id": "163:0", "name": "Stephen Timms", "text": "He studied at Cambridge."})
    assert doc.page_content == "Article subject: Stephen Timms\n\nHe studied at Cambridge."


def test_to_record_keeps_every_relationship():
    docs = [
        graph_doc(
            rel("Stephen Timms", "STUDIED_AT", "Emmanuel College, Cambridge", "Placeofstudy",
                start_year="1977", end_year="1978"),
            rel("Someone Else", "WORKED_AT", "Ofcom", "Employer"),  # other source: kept, stage 4 drops it
        ),
        graph_doc(),  # a chunk with nothing in it
        graph_doc(rel("stephen timms", "HELD_POST", "Minister of State for Pensions", "Post", start_year="2006")),
    ]
    record = to_record(163, "Stephen Timms", docs, ["163:0", "163:1", "163:2"])
    assert record == {
        "member_id": 163,
        "name": "Stephen Timms",
        "chunks": 3,
        "relationships": [
            {"source": "Stephen Timms", "type": "STUDIED_AT", "target": "Emmanuel College, Cambridge",
             "target_type": "Placeofstudy", "start_year": "1977", "end_year": "1978", "chunk": "163:0"},
            {"source": "Someone Else", "type": "WORKED_AT", "target": "Ofcom",
             "target_type": "Employer", "start_year": None, "end_year": None, "chunk": "163:0"},
            {"source": "stephen timms", "type": "HELD_POST", "target": "Minister of State for Pensions",
             "target_type": "Post", "start_year": "2006", "end_year": None, "chunk": "163:2"},
        ],
    }


# --- the run, with a stub in place of the transformer -------------------------------------------

# The first three MPs in house.json: 39 John Whittingdale, 40 Bernard Jenkin, 54 Julian Lewis.
CHUNKS = [
    {"id": "39:0", "member_id": 39, "name": "John Whittingdale", "text": "Studied at Oxford."},
    {"id": "39:1", "member_id": 39, "name": "John Whittingdale", "text": "Was a minister."},
    {"id": "40:0", "member_id": 40, "name": "Bernard Jenkin", "text": "Studied at Cambridge."},
    {"id": "54:0", "member_id": 54, "name": "Julian Lewis", "text": "BOOM"},
]


class StubTransformer:
    """Answers each document with one STUDIED_AT relationship; raises on text containing BOOM."""

    def __init__(self):
        self.calls = 0
        self.in_flight = 0
        self.most_in_flight = 0

    async def aconvert_to_graph_documents(self, documents):
        self.calls += 1
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        results = []
        for doc in documents:
            if "BOOM" in doc.page_content:
                raise RuntimeError("rate limited")
            name = doc.page_content.splitlines()[0].removeprefix("Article subject: ")
            results.append(graph_doc(rel(name, "STUDIED_AT", "Somewhere", "Placeofstudy")))
        return results


@pytest.fixture
def stub(tmp_path, monkeypatch):
    transformer = StubTransformer()
    monkeypatch.setattr(stage3_extract, "EXTRACTED_DIR", tmp_path / "extracted")
    monkeypatch.setattr(stage3_extract, "read_chunks", lambda: list(CHUNKS))
    monkeypatch.setattr(stage3_extract, "load_settings", lambda: Settings(openai_api_key="sk-test"))
    monkeypatch.setattr(stage3_extract, "build_transformer", lambda model: transformer)
    return transformer


def test_main_writes_a_file_per_member_then_skips_them(stub, tmp_path, capsys):
    stage3_extract.main(["--limit", "2"])
    out_dir = tmp_path / "extracted"
    assert sorted(p.name for p in out_dir.iterdir()) == ["39.json", "40.json"]
    record = json.loads((out_dir / "39.json").read_text())
    assert record["member_id"] == 39 and record["chunks"] == 2
    assert [r["chunk"] for r in record["relationships"]] == ["39:0", "39:1"]
    assert record["relationships"][0]["source"] == "John Whittingdale"
    assert stub.calls == 3
    assert "done 2, skipped 0, failed 0" in capsys.readouterr().out

    stage3_extract.main(["--limit", "2"])  # nothing left to do: no model calls
    assert stub.calls == 3
    assert "done 0, skipped 2, failed 0" in capsys.readouterr().out

    stage3_extract.main(["--limit", "2", "--force"])
    assert stub.calls == 6


def test_a_failed_chunk_means_no_file_and_the_member_is_reported(stub, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        stage3_extract.main([])
    assert exc.value.code == 1
    out_dir = tmp_path / "extracted"
    assert sorted(p.name for p in out_dir.iterdir()) == ["39.json", "40.json"]
    out = capsys.readouterr().out
    assert "done 2, skipped 0, failed 1" in out
    assert "54 Julian Lewis" in out and "rate limited" in out


def test_at_most_8_chunks_are_in_flight(stub, monkeypatch):
    many = [{"id": f"39:{n}", "member_id": 39, "name": "John Whittingdale", "text": "x"} for n in range(30)]
    monkeypatch.setattr(stage3_extract, "read_chunks", lambda: many)
    stage3_extract.main([])
    assert stub.calls == 30
    assert stub.most_in_flight == 8


def test_without_chunks_it_names_stage_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("common.CHUNKS_FILE", tmp_path / "chunks.jsonl")
    with pytest.raises(SystemExit) as exc:
        stage3_extract.main([])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("[error]") and "stage2_chunk.py" in out
