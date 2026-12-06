"""Offline tests for stage4_graph.py: one test per cleaning rule, name keys, the load queries, the command."""

import json
import re

import pytest

import stage4_graph
from common import Member
from stage4_graph import clean, load, name_key

TIMMS = Member(
    id=163, name="Stephen Timms", party="Labour", constituency="East Ham",
    gender="M", born="1955-07-29", member_since="1994-06-09", wikipedia="Stephen Timms",
)
GALE = Member(
    id=87, name="Roger Gale", party="Conservative", constituency="Herne Bay and Sandwich",
    gender="M", born="1943-08-20", member_since="1983-06-09", wikipedia="Roger Gale",
)
MEMBERS = [TIMMS, GALE]


def rel(target, type="STUDIED_AT", source="Stephen Timms", target_type="Placeofstudy",
        start=None, end=None, chunk="163:0"):
    return {"source": source, "type": type, "target": target, "target_type": target_type,
            "start_year": start, "end_year": end, "chunk": chunk}


def record(*relationships, member=TIMMS):
    return {"member_id": member.id, "name": member.name, "chunks": 1, "relationships": list(relationships)}


def targets(graph):
    return [e["target"] for e in graph["edges"]]


# name_key


def test_name_key_folds_case_the_punctuation_and_spaces():
    assert name_key("The University of Oxford") == "university of oxford"
    assert name_key("  Emmanuel College,   Cambridge ") == "emmanuel college cambridge"
    assert name_key("King's College London") == "kings college london"
    assert name_key("Theology Society") == "theology society"  # only a whole leading "the " goes


# the rules, in order


def test_a_relationship_from_another_person_is_dropped():
    graph = clean([record(
        rel("University of Oxford"),
        rel("Harvard", source="Barack Obama"),
        rel("Brunel University", source="Dr Stephen Timms"),  # titles and case do not matter
        rel("Ofcom", type="WORKED_AT", source="stephen timms", target_type="Employer"),
    )], MEMBERS)
    assert targets(graph) == ["University of Oxford", "Brunel University", "Ofcom"]
    assert graph["stats"]["dropped_other_source"] == 1
    assert graph["stats"]["raw"] == 4 and graph["stats"]["kept"] == 3


def test_only_the_four_types_are_kept_and_the_label_follows_the_type():
    graph = clean([record(
        rel("Emmanuel College", target_type="Person"),
        rel("Ann Timms", type="MARRIED_TO", target_type="Person"),
        rel("Newham Council", type="councillor_on", target_type="Council"),
        rel("IBM", type="WORKED_AT", target_type="Organization"),
        rel("Minister of State for Pensions", type="HELD_POST", target_type="Post"),
    )], MEMBERS)
    assert [(e["type"], e["label"], e["target"]) for e in graph["edges"]] == [
        ("STUDIED_AT", "PlaceOfStudy", "Emmanuel College"),
        ("COUNCILLOR_ON", "Council", "Newham Council"),
        ("WORKED_AT", "Employer", "IBM"),
        ("HELD_POST", "Post", "Minister of State for Pensions"),
    ]
    assert graph["stats"]["dropped_other_type"] == 1


def test_a_constituency_held_as_a_post_is_dropped():
    graph = clean([record(
        rel("Member of Parliament for East Ham", type="HELD_POST", target_type="Post"),
        rel("East Ham", type="HELD_POST", target_type="Post"),
        rel("MP for Newham North East", type="HELD_POST", target_type="Post"),  # a former seat
        rel("Herne Bay and Sandwich", type="HELD_POST", target_type="Post"),  # any MP's seat
        rel("Chief Secretary to the Treasury", type="HELD_POST", target_type="Post"),
        rel("Parliamentary Candidate for Herne Bay And Sandwich", type="HELD_POST", target_type="Post"),
        rel("Chief Secretary to the Treasury", type="HELD_POST", target_type="Post"),
        rel("East Ham", type="WORKED_AT", target_type="Employer"),  # only posts and councils are checked
    )], MEMBERS)
    assert targets(graph) == ["Chief Secretary to the Treasury", "East Ham"]
    assert graph["stats"]["dropped_constituency_post"] == 5


def test_a_constituency_held_as_a_council_is_dropped():
    graph = clean([record(
        rel("Herne Bay And Sandwich", type="COUNCILLOR_ON", target_type="Council", start="2015"),
        rel("Councillor for East Ham", type="COUNCILLOR_ON", target_type="Council"),
        rel("Newham London Borough Council", type="COUNCILLOR_ON", target_type="Council"),
    )], MEMBERS)
    assert targets(graph) == ["Newham London Borough Council"]
    assert graph["stats"]["dropped_constituency_post"] == 2


def test_a_councillor_seat_is_kept_only_on_a_council():
    graph = clean([record(
        rel("Public Administration And Constitutional Affairs Select Committee", type="COUNCILLOR_ON",
            target_type="Council"),
        rel("Privy Council", type="COUNCILLOR_ON", target_type="Council"),
        rel("Privy Council Of The United Kingdom", type="COUNCILLOR_ON", target_type="Council"),
        rel("House Of Commons", type="COUNCILLOR_ON", target_type="Council"),
        rel("2012 Local Elections", type="COUNCILLOR_ON", target_type="Localcouncil"),
        rel("Essex County Council", type="COUNCILLOR_ON", target_type="Localcouncil"),
        rel("Leeds City council", type="COUNCILLOR_ON", target_type="Council"),
        rel("London Borough Of Merton", type="COUNCILLOR_ON", target_type="Localcouncil"),  # a council by name
        rel("Chair of the Liaison Committee", type="HELD_POST", target_type="Post"),  # only councils are checked
    )], MEMBERS)
    assert targets(graph) == ["Essex County Council", "Leeds City council", "London Borough Of Merton",
                              "Chair of the Liaison Committee"]
    assert graph["stats"]["dropped_not_council"] == 5
    assert graph["stats"]["dropped_constituency_post"] == 0


def test_spelling_is_restored_from_the_chunk_text():
    texts = {
        "163:0": "He worked for BBC Radio London and studied at the University of Edinburgh.",
        "163:1": "He rejoined BBC Radio London in 1980.",
    }
    graph = clean([record(
        rel("Bbc Radio London", type="WORKED_AT", start="1972"),
        rel("University Of Edinburgh"),
        rel("Bbc Radio London", type="WORKED_AT", start="1980", chunk="163:1"),  # looked up in its own chunk
        rel("Ovum Ltd", type="WORKED_AT"),  # not in the text: kept as it came
        rel("Bbc Radio London", type="WORKED_AT", start="1990", chunk="163:9"),  # no text for the chunk
    )], MEMBERS, texts)
    # the most frequent spelling, "BBC Radio London", then names the merged node
    assert targets(graph) == ["BBC Radio London", "University of Edinburgh", "BBC Radio London", "Ovum Ltd",
                              "BBC Radio London"]


@pytest.mark.parametrize("target, text, spelling", [
    ("Derry City Council", "He was elected to Londonderry City Council in 1981 and later Derry City Council.",
     "Derry City Council"),  # not inside a longer word (Gregory Campbell's real chunk)
    ("Ford", "He studied at Oxford before working at Ford.", "Ford"),
    ("Labour Party", "the labour party movement grew, and he joined the Labour Party.", "Labour Party"),  # capital
    ("Bbc Radio London", "the bbc radio london archive", "bbc radio london"),  # only lower case: the first
    ("Ovum Ltd", "He worked for Ovum Limited.", "Ovum Ltd"),  # no whole match: as it came
    ("Ovum Ltd", None, "Ovum Ltd"),
])
def test_text_spelling_takes_a_whole_name_and_prefers_a_capital(target, text, spelling):
    assert stage4_graph.text_spelling(target, text) == spelling


def test_without_chunk_texts_targets_stay_as_they_came():
    graph = clean([record(rel("University Of Edinburgh"))], MEMBERS)
    assert targets(graph) == ["University Of Edinburgh"]


def test_spellings_of_one_name_are_merged_with_the_most_frequent_or_the_alias():
    graph = clean([record(
        rel("Oxford University", start="1990"),
        rel("the University of Oxford", start="1991"),
        rel("Emmanuel college, Cambridge", start="1977"),
        rel("Emmanuel College, Cambridge", start="1978"),
        rel("Emmanuel College Cambridge", start="1979"),
        rel("Emmanuel College, Cambridge", start="1980"),  # the most frequent spelling
        rel("Emmanuel College, Cambridge", type="WORKED_AT", target_type="Employer"),  # merged per label
    )], MEMBERS)
    assert targets(graph) == ["University of Oxford"] * 2 + ["Emmanuel College, Cambridge"] * 5
    # "Oxford University", "the University of Oxford", "Emmanuel college, Cambridge", "Emmanuel College Cambridge"
    assert graph["stats"]["merged_names"] == 4


def test_aliases_cover_spellings_seen_in_real_output():
    graph = clean([record(
        rel("Treasury", type="WORKED_AT", start="2001"),
        rel("HM Treasury", type="WORKED_AT", start="2005"),
        rel("Department for Health", type="WORKED_AT", start="2010"),
        rel("Department for Health & Social Care", type="WORKED_AT", start="2019"),
        rel("Department For Health And Social Care", type="WORKED_AT", start="2020"),
        rel("Cambridge", start="1980"),
        rel("Lincoln College at the University of Oxford", start="1990"),
    )], MEMBERS)
    assert targets(graph) == ["HM Treasury", "HM Treasury", "Department of Health",
                              "Department of Health and Social Care", "Department of Health and Social Care",
                              "University of Cambridge", "Lincoln College, Oxford"]


def test_aliases_stay_a_short_table_of_keys():
    assert len(stage4_graph.ALIASES) <= 15
    assert all(name_key(key) == key for key in stage4_graph.ALIASES)


@pytest.mark.parametrize(
    "raw, year",
    [("1994", "1994"), ("June 2010", "2010"), ("2010-05", "2010"), (None, None), ("present", None), (1997, "1997")],
)
def test_years_become_the_first_four_digits_or_null(raw, year):
    graph = clean([record(rel("Brunel University", start=raw, end=raw))], MEMBERS)
    edge = graph["edges"][0]
    assert edge["start_year"] == year and edge["end_year"] == year


def test_duplicates_of_mp_type_target_and_years_are_dropped():
    graph = clean([record(
        rel("Minister for Employment", type="HELD_POST", start="2008", chunk="163:0"),
        rel("minister for employment", type="HELD_POST", start="June 2008", chunk="163:2"),  # same after cleaning
        rel("Minister for Employment", type="HELD_POST", start="2024", chunk="163:3"),  # held again: kept
    )], MEMBERS)
    assert [(e["start_year"], e["source"]) for e in graph["edges"]] == [("2008", "163:0"), ("2024", "163:3")]
    assert graph["stats"]["dropped_duplicate"] == 1


def test_edges_are_in_the_shared_format():
    graph = clean([record(rel("Emmanuel College, Cambridge", start="1977", end="1978"))], MEMBERS)
    assert graph["edges"] == [{"mp": 163, "type": "STUDIED_AT", "label": "PlaceOfStudy",
                               "target": "Emmanuel College, Cambridge",
                               "start_year": "1977", "end_year": "1978", "source": "163:0"}]
    assert list(graph["stats"]) == ["raw", "kept", "dropped_other_source", "dropped_other_type",
                                    "dropped_constituency_post", "dropped_not_council", "dropped_duplicate",
                                    "merged_names"]


# load


class FakeGraph:
    """Records every query; answers the read-back counts."""

    def __init__(self):
        self.queries = []

    def query(self, cypher, params=None):
        self.queries.append((cypher, params))
        if "labels(n)" in cypher:
            return [{"label": "MP", "count": 2}]
        if "type(r)" in cypher:
            return [{"type": "MEMBER_OF", "count": 2}]
        return []


def test_load_empties_the_database_then_loads_mps_and_edges_with_parameters():
    edges = clean([record(rel("Brunel University", start="1977"), rel("IBM", type="WORKED_AT"))], MEMBERS)["edges"]
    fake = FakeGraph()
    counts = load(fake, MEMBERS, edges)

    assert fake.queries[0] == ("MATCH (n) DETACH DELETE n", None)
    writes = [(q, p) for q, p in fake.queries if p]
    mp_query, mp_params = writes[0]
    assert ":MP" in mp_query and "MEMBER_OF" in mp_query and "REPRESENTS" in mp_query
    assert [row["id"] for row in mp_params["rows"]] == [163, 87]
    assert mp_params["rows"][0]["party"] == "Labour" and mp_params["rows"][0]["constituency"] == "East Ham"
    by_type = {re.search(r"-\[r:(\w+)", q).group(1): p["rows"] for q, p in writes[1:]}
    assert set(by_type) == {"STUDIED_AT", "WORKED_AT"}  # one query per type that has edges
    assert by_type["STUDIED_AT"] == [
        {"mp": 163, "target": "Brunel University", "start_year": "1977", "end_year": None, "source": "163:0"}
    ]
    assert all("Stephen" not in q and "Brunel University" not in q for q, _ in fake.queries)  # values only in parameters
    assert counts == {"nodes": {"MP": 2}, "edges": {"MEMBER_OF": 2}}


# the command


def test_main_without_extracted_names_stage_3(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage4_graph, "EXTRACTED_DIR", tmp_path / "extracted")
    monkeypatch.setattr(stage4_graph, "GRAPH_FILE", tmp_path / "graph.json")
    with pytest.raises(SystemExit) as exc:
        stage4_graph.main([])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("[error]") and "stage3_extract.py" in out
    assert not (tmp_path / "graph.json").exists()


def test_main_no_load_writes_graph_json_without_touching_memgraph(tmp_path, monkeypatch, capsys):
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    raw = record(rel("Brunel University"), rel("Harvard", source="Someone Else"))
    (extracted / "163.json").write_text(json.dumps(raw))
    monkeypatch.setattr(stage4_graph, "EXTRACTED_DIR", extracted)
    monkeypatch.setattr(stage4_graph, "GRAPH_FILE", tmp_path / "graph.json")
    monkeypatch.setattr(stage4_graph, "CHUNKS_FILE", tmp_path / "chunks.jsonl")  # missing: carry on without it
    monkeypatch.setattr(stage4_graph, "connect_graph", lambda settings: pytest.fail("connected"))

    stage4_graph.main(["--no-load"])
    graph = json.loads((tmp_path / "graph.json").read_text())
    assert targets(graph) == ["Brunel University"]
    assert graph["stats"]["dropped_other_source"] == 1
    assert "kept 1" in capsys.readouterr().out


def test_main_restores_spelling_from_chunks_jsonl(tmp_path, monkeypatch):
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    (extracted / "163.json").write_text(json.dumps(record(rel("University Of Edinburgh"))))
    chunk = {"id": "163:0", "member_id": 163, "name": "Stephen Timms", "text": "Then the University of Edinburgh."}
    (tmp_path / "chunks.jsonl").write_text(json.dumps(chunk) + "\n")
    monkeypatch.setattr(stage4_graph, "EXTRACTED_DIR", extracted)
    monkeypatch.setattr(stage4_graph, "GRAPH_FILE", tmp_path / "graph.json")
    monkeypatch.setattr(stage4_graph, "CHUNKS_FILE", tmp_path / "chunks.jsonl")

    stage4_graph.main(["--no-load"])
    assert targets(json.loads((tmp_path / "graph.json").read_text())) == ["University of Edinburgh"]
