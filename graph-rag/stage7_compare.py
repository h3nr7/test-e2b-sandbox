"""Stage 7: run the same questions through the graph chat and through plain search, side by side.

Reads `questions.txt` (one question per line; blank lines and `#` lines are
skipped), the graph in Memgraph (stage 4) and the plain search index
(stage 5). Writes `data/compare.md`: for each question, the graph's lookups,
the graph's answer, the chunks plain search used and the plain answer. Each
question gets a fresh graph conversation. Nothing is scored: you read it.
About two model calls per question for plain search (one embedding, one
answer), and two to eight for the graph.

    uv run stage7_compare.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from common import COMPARE_FILE, ROOT, fail, load_settings, require_loaded_graph
from plain_rag import PlainRag
from stage6_chat import GraphChat

QUESTIONS_FILE = ROOT / "questions.txt"


def read_questions(path: Path) -> list[str]:
    """The questions in the file, in order, without blank lines and `#` comments."""
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def section(n: int, question: str, tool_lines: list[str], graph_answer: str, hits: list[dict],
            plain_answer: str) -> str:
    """One question's part of compare.md."""
    lookups = "\n".join(tool_lines) or "(no lookups)"
    used = "\n".join(f"- {h['id']} {h['name']} ({h['score']:.3f})" for h in hits)
    return (f"## {n}. {question}\n\n"
            f"### Graph\n\n```\n{lookups}\n```\n\n{graph_answer}\n\n"
            f"### Plain search\n\nChunks used:\n\n{used}\n\n{plain_answer}\n")


def main() -> None:
    if not QUESTIONS_FILE.exists():
        fail(f"no {QUESTIONS_FILE.name}: write one question per line in graph-rag/{QUESTIONS_FILE.name}")
    questions = read_questions(QUESTIONS_FILE)
    if not questions:
        fail(f"{QUESTIONS_FILE.name} has no questions")
    settings = load_settings()

    tool_lines: list[str] = []  # the current question's [tool] lines

    def echo(line: str) -> None:
        print(line, flush=True)
        tool_lines.append(line)

    chat = GraphChat(settings, echo=echo)  # stops with the docker compose hint if Memgraph is down
    require_loaded_graph(chat.graph)  # stops naming stage 4 if nothing was loaded
    plain = PlainRag(settings)  # stops naming stage 5 if there is no index

    sections = []
    for n, question in enumerate(questions, start=1):
        print(f"\n=== {n}/{len(questions)} {question}", flush=True)
        tool_lines.clear()
        try:
            graph_answer = chat.ask(question, thread=f"question-{n}")
        except Exception as error:  # an API error on one question: record it and carry on
            graph_answer = f"(error: {type(error).__name__}: {error})"
        print(f"[graph] {graph_answer}", flush=True)
        try:
            plain_answer, hits = plain.answer(question)
        except Exception as error:
            plain_answer, hits = f"(error: {type(error).__name__}: {error})", []
        print("[hits] " + ", ".join(f"{h['id']} {h['name']}" for h in hits), flush=True)
        print(f"[plain] {plain_answer}", flush=True)
        sections.append(section(n, question, list(tool_lines), graph_answer, hits, plain_answer))

    [row] = chat.graph.query("MATCH (m:MP) WHERE (m)-[:STUDIED_AT|WORKED_AT|COUNCILLOR_ON|HELD_POST]->() "
                             "RETURN count(m) AS mps")
    header = (f"# Graph chat and plain search, side by side\n\n"
              f"{len(questions)} questions from {QUESTIONS_FILE.name}, run on {date.today()} with "
              f"{settings.openai_model}. The graph had extracted facts for {row['mps']} MPs; plain search "
              f"had {len(plain.ids)} chunks.\n")
    COMPARE_FILE.write_text("\n".join([header, *sections]))
    print(f"\n{len(questions)} questions -> data/{COMPARE_FILE.name}", flush=True)


if __name__ == "__main__":
    main()
