"""Offline tests for stage6_chat.py and stage7_compare.py: the read-only check, the tools, the chat, the comparison.

The graph is a fake object with a `query(cypher, params)` method and the chat
model is a scripted stub, so nothing here needs Memgraph, a key or the network.
"""

import io
import sys

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import common
import stage6_chat
import stage7_compare
from common import Settings
from stage6_chat import GraphChat, build_tools, is_read_only

SETTINGS = Settings(openai_api_key="test", openai_model="some-model")


class FakeGraph:
    """Stands in for MemgraphLangChain: records each query and answers `rows` (or `rows(cypher)`), or raises `error`."""

    def __init__(self, rows=None, error=None):
        self.calls: list[tuple[str, dict]] = []
        self.rows = rows if rows is not None else []
        self.error = error

    def query(self, cypher, params=None):
        self.calls.append((cypher, params or {}))
        if self.error:
            raise self.error
        return self.rows(cypher) if callable(self.rows) else self.rows


class FakeModel:
    """Stands in for ChatOpenAI: returns scripted replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]  # the last one repeats
        return reply.model_copy()


def call(name, call_id, **args):
    """A model reply that asks for one tool call."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def tools_by_name(graph):
    return {t.name: t for t in build_tools(graph)}


# --- is_read_only ---------------------------------------------------------------


def test_read_only_accepts_a_match_return():
    assert is_read_only("MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy) RETURN m.name, p.name")
    assert is_read_only("MATCH p = (a:MP {name: 'A'})-[*BFS ..4]-(b:MP {name: 'B'}) RETURN nodes(p)")
    assert is_read_only("MATCH (m:MP) WHERE m.member_since < '2000' RETURN count(m) AS total")
    assert is_read_only("MATCH (n) WHERE n.name = 'Created Equal Trust' RETURN n")  # a word inside a word is fine


@pytest.mark.parametrize("word", ["CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "DROP", "LOAD", "CALL",
                                  "FOREACH", "ALTER", "GRANT", "REVOKE", "DENY", "TERMINATE", "STORAGE", "RECOVER",
                                  "FREE", "ANALYZE", "LOCK", "UNLOCK", "REGISTER"])
def test_read_only_rejects_each_write_word_in_any_case(word):
    for spelling in (word, word.lower(), word.capitalize()):
        assert not is_read_only(f"MATCH (n:MP) {spelling} n RETURN n"), spelling


# Each of these changed the graph on a real Memgraph 3.14: a number needs no space before a keyword.
WRITE_AFTER_A_NUMBER = [
    "MATCH (n:MP) WHERE n.id > 0SET n.name = 'x'",
    "UNWIND [1] AS x WITH x WHERE x = 1CREATE (m:Hacked)",
    "MATCH (n) WHERE n.id > 0REMOVE n:MP",
    "MATCH (n:MP) WITH n SKIP 0MERGE (p:X)",
    "MATCH ()-[r]->() WITH r LIMIT 99999999DELETE r",
    "MATCH (n:MP) WHERE n.id < 0xaSET n.hex = 2",  # a hexadecimal number ends in a letter
]


@pytest.mark.parametrize("query", WRITE_AFTER_A_NUMBER)
def test_read_only_rejects_a_write_word_right_after_a_number(query):
    assert not is_read_only(query)


@pytest.mark.parametrize("query", [
    "STORAGE MODE IN_MEMORY_ANALYTICAL", 'RECOVER SNAPSHOT "/x" FORCE', 'TERMINATE TRANSACTIONS "1"',
    "ALTER USER x", "GRANT ALL PRIVILEGES TO x", "REVOKE ALL PRIVILEGES FROM x", "DENY ALL PRIVILEGES TO x",
    "FREE MEMORY", "ANALYZE GRAPH", "LOCK DATA DIRECTORY", "UNLOCK DATA DIRECTORY", "START ALL STREAMS",
    "STOP ALL STREAMS", 'REGISTER REPLICA r SYNC TO "127.0.0.1:10000"', "PROFILE MATCH (n) RETURN n",
])
def test_read_only_rejects_memgraph_admin_statements(query):
    assert not is_read_only(query)


@pytest.mark.parametrize("query", [
    "MATCH (n:MP) RETURN n.offset, n.reset",  # a write word inside a longer word is fine
    "MATCH (c:Constituency) WHERE c.name CONTAINS 'Somerset' RETURN c.name",
    "  match (m:MP) return m.name",
    "OPTIONAL MATCH (m:MP)-[:HELD_POST]->(p) RETURN p.name",
    "WITH 'Leeds' AS t MATCH (n) WHERE n.name CONTAINS t RETURN n.name",
    "UNWIND ['a', 'b'] AS x RETURN x",
    "RETURN 1",
    "SHOW INDEX INFO",  # (SHOW STORAGE INFO is refused for the word STORAGE: the safe side)
])
def test_read_only_accepts_reads_that_start_with_a_read_clause(query):
    assert is_read_only(query)


@pytest.mark.parametrize("query", WRITE_AFTER_A_NUMBER + ["FREE MEMORY", "STORAGE MODE IN_MEMORY_ANALYTICAL"])
def test_run_cypher_refuses_the_bypasses_without_touching_the_graph(query):
    graph = FakeGraph()
    output = tools_by_name(graph)["run_cypher"].invoke({"query": query})
    assert graph.calls == []
    assert output.splitlines()[0] == "refused"


# --- the tools ------------------------------------------------------------------


def test_find_nodes_searches_names_without_case_and_lists_the_best_connected_first():
    graph = FakeGraph(rows=[{"label": "PlaceOfStudy", "name": "University of Oxford", "edges": 3},
                            {"label": "Constituency", "name": "Oxford East", "edges": 1}])
    output = tools_by_name(graph)["find_nodes"].invoke({"text": "oxford"})

    cypher, params = graph.calls[0]
    assert "toLower(n.name) CONTAINS toLower($text)" in cypher
    assert "LIMIT 25" in cypher and "DESC" in cypher
    assert params == {"text": "oxford"}
    assert output.splitlines()[0] == "2 nodes"
    assert "PlaceOfStudy | University of Oxford | 3 edges" in output


def test_find_nodes_with_nothing_found_says_so():
    output = tools_by_name(FakeGraph(rows=[]))["find_nodes"].invoke({"text": "atlantis"})
    assert output.splitlines()[0] == "0 nodes"
    assert "No node" in output


def test_run_cypher_returns_the_rows():
    graph = FakeGraph(rows=[{"m.name": "Ann Example"}, {"m.name": "Bob Sample"}])
    output = tools_by_name(graph)["run_cypher"].invoke({"query": "MATCH (m:MP) RETURN m.name"})
    assert graph.calls == [("MATCH (m:MP) RETURN m.name", {})]
    assert output.splitlines()[0] == "2 rows"
    assert "Ann Example" in output and "Bob Sample" in output


def test_run_cypher_refuses_a_write_without_touching_the_graph():
    graph = FakeGraph()
    output = tools_by_name(graph)["run_cypher"].invoke({"query": "MATCH (n) DETACH DELETE n"})
    assert graph.calls == []
    assert output.splitlines()[0] == "refused"


def test_run_cypher_shows_at_most_50_rows_and_says_how_many_more():
    graph = FakeGraph(rows=[{"n": i} for i in range(120)])
    output = tools_by_name(graph)["run_cypher"].invoke({"query": "MATCH (n) RETURN id(n) AS n"})
    assert output.splitlines()[0] == "120 rows"
    assert '{"n": 49}' in output and '{"n": 50}' not in output
    assert "70 more rows not shown" in output


def test_run_cypher_returns_a_database_error_as_text():
    graph = FakeGraph(error=RuntimeError("Unbound variable: x\nmore detail"))
    output = tools_by_name(graph)["run_cypher"].invoke({"query": "MATCH (n) RETURN x"})
    assert output.splitlines()[0] == "error: Unbound variable: x"
    assert "more detail" in output


# --- GraphChat ----------------------------------------------------------------


@pytest.fixture
def make_chat(monkeypatch):
    """Build a GraphChat on a fake graph and a scripted model; returns (chat, model, graph, lines)."""

    def make(replies, graph=None):
        graph = graph or FakeGraph(rows=[{"m.name": "Ann Example"}, {"m.name": "Bob Sample"}])
        model = FakeModel(replies)
        monkeypatch.setattr(stage6_chat, "connect_graph", lambda settings: graph)
        monkeypatch.setattr(stage6_chat, "ChatOpenAI", lambda **kwargs: model)
        lines: list[str] = []
        return GraphChat(SETTINGS, echo=lines.append), model, graph, lines

    return make


def leeds_rows(cypher):
    if "toLower($text)" in cypher:  # find_nodes
        return [{"label": "PlaceOfStudy", "name": "University of Leeds", "edges": 2},
                {"label": "Council", "name": "Leeds City Council", "edges": 1}]
    return [{"m.name": "Ann Example"}, {"m.name": "Bob Sample"}]


def test_ask_prints_each_lookup_then_returns_the_answer(make_chat):
    chat, model, graph, lines = make_chat(graph=FakeGraph(rows=leeds_rows), replies=[
        call("find_nodes", "c1", text="leeds"),
        call("run_cypher", "c2", query="MATCH (m:MP)-[:STUDIED_AT]->(p)\n  WHERE p.name = 'University of Leeds'\n"
                                       "  RETURN m.name"),
        AIMessage(content="Ann Example and Bob Sample studied at the University of Leeds."),
    ])
    answer = chat.ask("which MPs studied at Leeds?")

    assert answer == "Ann Example and Bob Sample studied at the University of Leeds."
    assert lines == [
        "[tool] find_nodes: leeds",
        "       -> 2 nodes",
        "[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(p) WHERE p.name = 'University of Leeds' RETURN m.name",
        "       -> 2 rows",
    ]
    assert "MATCH (m:MP)" in graph.calls[1][0]


def test_a_refused_query_is_printed_as_refused(make_chat):
    chat, _, graph, lines = make_chat([call("run_cypher", "c1", query="MATCH (n) DETACH DELETE n"),
                                       AIMessage(content="I can only read the graph.")])
    chat.ask("delete everything")
    assert lines[-1] == "       -> refused"
    assert graph.calls == []


def test_the_system_prompt_holds_the_schema_and_the_rules(make_chat):
    chat, model, _, _ = make_chat([AIMessage(content="ok")])
    chat.ask("hello")
    prompt = model.calls[0][0].content
    for needed in ("MEMBER_OF", "REPRESENTS", "STUDIED_AT", "WORKED_AT", "COUNCILLOR_ON", "HELD_POST",
                   "PlaceOfStudy", "start_year", "source", "*BFS ..4", "shortestPath", "find_nodes", "count()"):
        assert needed in prompt, needed
    assert "memory" in prompt  # answer from the graph, never from memory


def test_the_conversation_is_remembered_within_a_thread_and_not_across(make_chat):
    chat, model, _, _ = make_chat([AIMessage(content="first answer"), AIMessage(content="second answer"),
                                   AIMessage(content="third answer")])
    chat.ask("which MPs studied at Leeds?")
    chat.ask("and which of them are Labour?")
    second = [m.content for m in model.calls[1]]
    assert "which MPs studied at Leeds?" in second and "first answer" in second

    chat.ask("a new question", thread="other")
    assert "which MPs studied at Leeds?" not in [m.content for m in model.calls[2]]


def test_the_turn_cap_gives_a_clear_reply_and_the_chat_carries_on(make_chat):
    chat, model, _, _ = make_chat([call("run_cypher", f"c{i}", query="MATCH (n) RETURN n") for i in range(20)])
    answer = chat.ask("loop forever")
    assert "8 model turns" in answer
    assert len(model.calls) == stage6_chat.MAX_TURNS

    model.replies = [AIMessage(content="back to normal")]
    assert chat.ask("something else") == "back to normal"
    # every tool call the model made has its answer, or OpenAI would refuse the history
    sent = model.calls[-1]
    asked = {c["id"] for m in sent if isinstance(m, AIMessage) for c in m.tool_calls}
    answered = {m.tool_call_id for m in sent if isinstance(m, ToolMessage)}
    assert asked == answered


# --- the terminal --------------------------------------------------------------


class FakePlain:
    """Stands in for PlainRag: one hit and an answer that repeats the question."""

    ids = ["1:0"]

    def __init__(self, settings):
        pass

    def answer(self, question):
        return f"plain answer to {question}", [{"id": "1:0", "name": "Ann Example", "score": 0.9, "text": "..."}]


def test_main_reads_piped_lines_answers_and_handles_the_commands(make_chat, monkeypatch, capsys):
    make_chat([AIMessage(content="graph answer")], graph=FakeGraph(rows=[{"mps": 650, "facts": 12}]))
    monkeypatch.setattr(stage6_chat, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(stage6_chat, "PlainRag", FakePlain)
    monkeypatch.setattr(sys, "stdin", io.StringIO("which MPs studied at Leeds?\n\n/plain where did Ann study?\n"
                                                  "/quit\nnever read\n"))
    assert stage6_chat.main() == 0
    out = capsys.readouterr().out
    assert "650 MPs, 12 extracted facts" in out
    assert "> which MPs studied at Leeds?\n[chat] graph answer" in out
    assert "> /plain where did Ann study?" in out
    assert "1:0" in out and "Ann Example" in out
    assert "[plain] plain answer to where did Ann study?" in out
    assert "never read" not in out


def test_main_ends_at_the_end_of_input(make_chat, monkeypatch, capsys):
    make_chat([AIMessage(content="graph answer")], graph=FakeGraph(rows=[{"mps": 650, "facts": 12}]))
    monkeypatch.setattr(stage6_chat, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\n"))
    assert stage6_chat.main() == 0
    assert "[chat] graph answer" in capsys.readouterr().out


class Unreachable:
    def __init__(self, **kwargs):
        pass

    def query(self, cypher, params=None):
        raise OSError("connection refused")


@pytest.mark.parametrize("stage", [stage6_chat, stage7_compare])
def test_with_memgraph_stopped_stages_6_and_7_name_docker_compose(stage, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(common, "MemgraphLangChain", Unreachable)
    monkeypatch.setattr(stage, "load_settings", lambda: SETTINGS)
    questions = tmp_path / "questions.txt"
    questions.write_text("one?\n")
    monkeypatch.setattr(stage7_compare, "QUESTIONS_FILE", questions)
    with pytest.raises(SystemExit) as exc:
        stage.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("[error] Memgraph is not reachable") and "docker compose up -d" in out


@pytest.mark.parametrize("stage", [stage6_chat, stage7_compare])
def test_with_an_empty_graph_stages_6_and_7_name_stage_4_before_any_model_call(stage, make_chat, tmp_path,
                                                                              monkeypatch, capsys):
    _, model, _, _ = make_chat([AIMessage(content="the graph holds nothing")],
                               graph=FakeGraph(rows=[{"mps": 0, "facts": 0}]))
    monkeypatch.setattr(stage, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(stage, "PlainRag", FakePlain)
    monkeypatch.setattr(sys, "stdin", io.StringIO("which MPs studied at Leeds?\n"))
    questions = tmp_path / "questions.txt"
    questions.write_text("one?\n")
    monkeypatch.setattr(stage7_compare, "QUESTIONS_FILE", questions)
    monkeypatch.setattr(stage7_compare, "COMPARE_FILE", tmp_path / "compare.md")
    with pytest.raises(SystemExit) as exc:
        stage.main()
    assert exc.value.code == 1
    assert capsys.readouterr().out == "[error] the graph is empty: run `uv run stage4_graph.py` first\n"
    assert model.calls == []


# --- stage 7 ------------------------------------------------------------------


def test_read_questions_skips_blank_and_comment_lines(tmp_path):
    path = tmp_path / "questions.txt"
    path.write_text("# a comment\n\nWhich MPs studied at Leeds?\n   \n  How many MPs are Labour?  \n#another\n")
    assert stage7_compare.read_questions(path) == ["Which MPs studied at Leeds?", "How many MPs are Labour?"]


def test_compare_writes_every_question_with_both_answers(make_chat, tmp_path, monkeypatch, capsys):
    chat_replies = [call("run_cypher", "c1", query="MATCH (m:MP) RETURN m.name"), AIMessage(content="graph says A"),
                    call("run_cypher", "c2", query="MATCH (m:MP) RETURN count(m)"), AIMessage(content="graph says B")]
    _, model, _, _ = make_chat(chat_replies, graph=FakeGraph(rows=[{"mps": 3}]))
    questions = tmp_path / "questions.txt"
    questions.write_text("# kinds\nFirst question?\n\nSecond question?\n")
    out_file = tmp_path / "compare.md"
    monkeypatch.setattr(stage7_compare, "QUESTIONS_FILE", questions)
    monkeypatch.setattr(stage7_compare, "COMPARE_FILE", out_file)
    monkeypatch.setattr(stage7_compare, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(stage7_compare, "PlainRag", FakePlain)

    stage7_compare.main()
    text = out_file.read_text()
    assert text.index("First question?") < text.index("Second question?")
    for needed in ("[tool] run_cypher: MATCH (m:MP) RETURN m.name", "graph says A",
                   "[tool] run_cypher: MATCH (m:MP) RETURN count(m)", "graph says B",
                   "plain answer to First question?", "plain answer to Second question?", "1:0 Ann Example"):
        assert needed in text, needed
    assert "First question?" not in [m.content for m in model.calls[2]]  # a fresh conversation per question
    printed = capsys.readouterr().out
    assert "graph says A" in printed and "plain answer to Second question?" in printed
    assert "compare.md" in printed


def test_compare_without_questions_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage7_compare, "QUESTIONS_FILE", tmp_path / "missing.txt")
    with pytest.raises(SystemExit) as exc:
        stage7_compare.main()
    assert exc.value.code == 1
    assert capsys.readouterr().out.startswith("[error]")
