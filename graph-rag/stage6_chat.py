"""Stage 6: chat with the graph. The model answers by writing Cypher, and every lookup is printed.

Reads the graph in Memgraph (loaded by stage 4) and, for `/plain`, the plain
search index (stage 5). Writes nothing. Each message goes to a LangGraph
tool-calling loop with two tools:

  find_nodes(text)   nodes whose name contains the text, to learn the exact names
  run_cypher(query)  one read-only Cypher query; a write is refused

Each lookup is printed as it happens, then the answer:

    > which MPs studied at the LSE?
    [tool] find_nodes: london school of economics
           -> 1 node
    [tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy {name: ...}) RETURN m.name
           -> 7 rows
    [chat] 7 MPs studied at the London School of Economics: ...

Commands: `/plain <question>` answers with plain search instead; `/quit`
ends. Piped input works, one message per line.

    uv run stage6_chat.py
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterator

from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from agent import build_loop
from common import Settings, connect_graph, load_settings, require_loaded_graph
from plain_rag import PlainRag

MAX_TURNS = 8  # model turns per message
MAX_ROWS = 50  # rows of a query result the model sees
FIND_LIMIT = 25  # nodes find_nodes returns

# The read-only check (is_read_only), three rules, all ignoring case:
# 1. A query must start with a read clause. Memgraph's admin statements (STORAGE MODE, FREE MEMORY,
#    LOCK DATA DIRECTORY, START ALL STREAMS, REGISTER REPLICA, ...) start with other words, so
#    this refuses all of them, listed below or not.
READ_START = re.compile(r"\s*(MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN|SHOW)(?![A-Za-z_])", re.IGNORECASE)
# 2. No write word anywhere, unless it is part of a longer word ("offset", "Somerset"). A digit
#    right before still counts: Cypher needs no space after a number ("WHERE n.id > 0SET ...").
#    First the openCypher writes, then Memgraph's statements that change state (each of these
#    passed the old guard on Memgraph 3.14); rule 1 already refuses those, this is a second net.
WRITE_WORDS = re.compile(r"(?<![A-Za-z_])(CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|LOAD|CALL|FOREACH"
                         r"|ALTER|GRANT|REVOKE|DENY|TERMINATE|STORAGE|RECOVER|FREE|ANALYZE|LOCK|UNLOCK|REGISTER)"
                         r"(?![A-Za-z_])", re.IGNORECASE)
# 3. No hexadecimal number: it can end in a letter, which hides a write word ("n.id < 0xaSET ...").
HEX_NUMBER = re.compile(r"\b0x", re.IGNORECASE)

SYSTEM_PROMPT = f"""\
You answer questions about UK MPs from a knowledge graph in Memgraph. You can \
only reach it through two tools: find_nodes(text) finds nodes whose name \
contains the text, and run_cypher(query) runs one read-only Cypher query.

## The graph

Nodes. Every node has a `name`.
- MP: all 650 current MPs. Also `id` (Parliament member ID), `gender`, \
`born` and `member_since` (dates as "YYYY-MM-DD" strings).
- Party, Constituency: from Parliament's data. Every MP has one of each. \
"Labour" and "Labour (Co-op)" are two separate Party nodes.
- PlaceOfStudy, Employer, Council, Post: extracted from the MPs' Wikipedia \
articles by a language model. Only MPs whose article has been processed have \
them, so these facts are incomplete. A college is a separate node from its \
university ("Balliol College, Oxford" and "University of Oxford"), and one \
place can appear under two names.

Relationships, all from an MP:
- (:MP)-[:MEMBER_OF]->(:Party)
- (:MP)-[:REPRESENTS]->(:Constituency)
- (:MP)-[:STUDIED_AT]->(:PlaceOfStudy)   a school, college or university
- (:MP)-[:WORKED_AT]->(:Employer)        a job before or outside Parliament, or a government department
- (:MP)-[:COUNCILLOR_ON]->(:Council)     an elected seat on a local council
- (:MP)-[:HELD_POST]->(:Post)            a ministerial, shadow, committee, party or other post
The last four carry `source`, the chunk of Wikipedia text the fact came from \
("<member id>:<n>"), and, when the text gave them, `start_year` and \
`end_year`: four-digit strings, absent when unknown.

## Memgraph's Cypher

- There is no shortestPath() or allShortestPaths(). For a path use \
`MATCH p = (a:MP {{name: 'A'}})-[*BFS ..4]-(b:MP {{name: 'B'}})`. To skip the \
party link: `-[*BFS ..4 (r, n | type(r) <> 'MEMBER_OF')]-`. Return \
`[x IN nodes(p) | x.name]` and `[r IN relationships(p) | type(r)]`.
- Match text without case: `toLower(n.name) CONTAINS toLower('text')`.
- A name with an apostrophe goes in double quotes: `{{name: "King's College London"}}`.
- Labels and relationship types cannot be parameters: write them in the query.
- Years are strings: compare as strings (`r.start_year >= '2010'`) or use toInteger().
- An MP can have two edges to one node (different years): use DISTINCT.

## Rules

1. Look names up with find_nodes before using them in a query (party names \
too), and use the exact names it returns. If several nodes fit (a college and its university, \
two spellings), use all that fit and say which.
2. Answer only from the results of your queries, never from your own memory \
of UK politics. If the graph does not hold the answer, say plainly that the \
graph does not hold it. Do not guess.
3. Use count() for totals: a result shows at most {MAX_ROWS} rows.
4. Name the facts you used, e.g. "STUDIED_AT University of Leeds (1990-1993)".
5. For "what links A and B", look for a shared place of study, employer, \
council or post, or a path that avoids the party, before a shared party.
6. You can only read the graph. Refuse to change it.
7. Keep answers short."""


def is_read_only(query: str) -> bool:
    """True only for a query that starts with a read clause and holds no write word and no hex number.

    Crude on purpose: a name containing one of the words as a whole word is
    refused too, which is the safe side to be wrong on. A first line of
    defence for a demo, not a security boundary.
    """
    return bool(READ_START.match(query)) and not WRITE_WORDS.search(query) and not HEX_NUMBER.search(query)


def one_line(text: str) -> str:
    """The text with every run of whitespace made one space, for printing a query on one line."""
    return " ".join(text.split())


def build_tools(graph) -> list[BaseTool]:
    """The chat's two tools over `graph` (anything with `query(cypher, params)`).

    Each tool's output starts with a one-line summary ("7 rows", "refused",
    "error: ..."); the chat prints that line after the `[tool]` line.
    """

    @tool
    def find_nodes(text: str) -> str:
        """Nodes whose name contains `text` (any case), best connected first: label, exact name, edge count."""
        rows = graph.query(
            "MATCH (n) WHERE toLower(n.name) CONTAINS toLower($text) "
            "RETURN labels(n)[0] AS label, n.name AS name, degree(n) AS edges "
            f"ORDER BY edges DESC, name LIMIT {FIND_LIMIT}",
            {"text": text},
        )
        if not rows:
            return f"0 nodes\nNo node has a name containing '{text}'. Try a shorter or different part of the name."
        lines = [f"{r['label']} | {r['name']} | {r['edges']} edges" for r in rows]
        return f"{len(rows)} {'node' if len(rows) == 1 else 'nodes'}\n" + "\n".join(lines)

    @tool
    def run_cypher(query: str) -> str:
        """Run one read-only Cypher query on the graph and return the rows as JSON, at most 50."""
        if not is_read_only(query):
            return "refused\nOnly read-only queries are allowed: start with MATCH, OPTIONAL MATCH, WITH, " \
                   "UNWIND, RETURN or SHOW, and use no CREATE, MERGE, SET, DELETE, DETACH, REMOVE, DROP, " \
                   "LOAD, CALL, FOREACH or admin command, and no hex numbers."
        try:
            rows = graph.query(query, {})
        except Exception as error:  # bad Cypher: give the error back so the model can fix its query
            message = str(error).strip() or type(error).__name__
            return f"error: {message.splitlines()[0]}\n{message}"
        lines = [json.dumps(row, ensure_ascii=False, default=str) for row in rows[:MAX_ROWS]]
        if len(rows) > MAX_ROWS:
            lines.append(f"... {len(rows) - MAX_ROWS} more rows not shown; use count() for totals.")
        return f"{len(rows)} {'row' if len(rows) == 1 else 'rows'}\n" + "\n".join(lines)

    return [find_nodes, run_cypher]


class GraphChat:
    """The graph chat: a tool-calling loop over Memgraph that remembers each conversation (thread)."""

    def __init__(self, settings: Settings, echo: Callable[[str], None] = print):
        self.echo = echo  # where the [tool] lines go; stage 7 swaps it to collect them
        self.graph = connect_graph(settings)  # stops with the docker compose hint if Memgraph is down
        tools = build_tools(self.graph)
        model = ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key, temperature=0)
        self.loop = build_loop(model.bind_tools(tools), tools, SYSTEM_PROMPT,
                               checkpointer=InMemorySaver(), on_tool=self.show_tool)

    def show_tool(self, name: str, args: dict, output: str, turn: int) -> None:
        """build_loop's on_tool callback: the call on one line, then the first line of its result."""
        argument = one_line(" ".join(str(v) for v in args.values()))
        self.echo(f"[tool] {name}: {argument}")
        self.echo(f"       -> {output.splitlines()[0] if output else 'nothing'}")

    def ask(self, question: str, thread: str = "chat") -> str:
        """Answer one message in a conversation; earlier messages in the same thread are remembered."""
        # A model turn and its tool calls are two steps, so the cap stops right after a tool step:
        # every tool call has its result, and the next message in the thread carries on normally.
        config = {"configurable": {"thread_id": thread}, "recursion_limit": 2 * MAX_TURNS}
        try:
            final = self.loop.invoke({"messages": [HumanMessage(question)]}, config)
        except GraphRecursionError:
            return f"(stopped: that took more than {MAX_TURNS} model turns. Ask again, more narrowly.)"
        return final["messages"][-1].text


def read_lines() -> Iterator[str]:
    """Your messages: from the `> ` prompt in a terminal, or one per line when piped (echoed as `> line`)."""
    while True:
        try:
            line = input("> ") if sys.stdin.isatty() else next(sys.stdin)
        except (EOFError, StopIteration):
            return
        line = line.strip()
        if not line:
            continue
        if not sys.stdin.isatty():
            print(f"> {line}", flush=True)
        yield line


def show_plain(settings: Settings, question: str, plain: PlainRag | None) -> PlainRag | None:
    """`/plain <question>`: the plain-search hits and answer. Loads the index on first use."""
    if not question:
        print("[plain] usage: /plain <question>")
        return plain
    try:
        plain = plain or PlainRag(settings)
    except SystemExit:  # no index yet: PlainRag printed the [error] line; keep the chat open
        return None
    answer, hits = plain.answer(question)
    print(f"[hits] {len(hits)} passages: " + ", ".join(f"{h['id']} {h['name']}" for h in hits))
    print(f"[plain] {answer}", flush=True)
    return plain


def main() -> int:
    settings = load_settings()
    chat = GraphChat(settings)
    require_loaded_graph(chat.graph)
    [row] = chat.graph.query("MATCH (m:MP) OPTIONAL MATCH (m)-[r:STUDIED_AT|WORKED_AT|COUNCILLOR_ON|HELD_POST]->() "
                             "RETURN count(DISTINCT m) AS mps, count(r) AS facts")
    print(f"[chat] graph: {row['mps']} MPs, {row['facts']} extracted facts. Commands: /plain <question>, /quit",
          flush=True)

    plain = None
    for line in read_lines():
        if line == "/quit":
            break
        try:
            if line.startswith("/plain"):
                plain = show_plain(settings, line.removeprefix("/plain").strip(), plain)
            else:
                print(f"[chat] {chat.ask(line)}", flush=True)
        except Exception as error:  # a network or API error: report it and keep the chat open
            print(f"[chat] (error: {type(error).__name__}: {error})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
