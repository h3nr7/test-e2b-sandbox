# E2B sandbox spikes

Throwaway experiments with [E2B](https://e2b.dev) sandboxes driven by
LangGraph agents on OpenAI models. Each spike is a self-contained folder with
its own `pyproject.toml`, lockfile and README, and runs on its own.

| Folder | What it tests | Linear |
|---|---|---|
| [`single-agent/`](single-agent/) | One agent loop creates a sandbox, fetches a page with bash, saves notes, reads them back and answers. | H3N-275 |
| [`orchestrator/`](orchestrator/) | A main agent splits a prompt into up to 3 tasks and delegates them to parallel sub-agents, each in its own sandbox, then combines their reports. | H3N-277 |
| [`chat-jobs/`](chat-jobs/) | A terminal chat about UK MPs queues research jobs; one worker runs them in order, each as a sub-agent in an E2B sandbox with a headless browser and Crawlee, while the chat carries on. | H3N-278 |
| [`graph-rag/`](graph-rag/) | A GraphRAG over UK MPs: Wikipedia articles become a knowledge graph in Memgraph, in seven stages you run one at a time; a chat answers by writing Cypher, and plain text search is run alongside for comparison. No E2B. | H3N-285 |

## Setup

All the spikes read their keys from one `.env` at the repo root:

```
cp .env.example .env    # then set E2B_API_KEY and OPENAI_API_KEY
```

`OPENAI_MODEL` is optional (default `gpt-5.4-mini`). Needs Python 3.12 and
[uv](https://docs.astral.sh/uv/). `graph-rag/` needs only `OPENAI_API_KEY`, and
Docker for its graph database.

## Run a spike

```
cd single-agent && uv run main.py
cd orchestrator && uv run main.py
cd chat-jobs && uv run main.py      # build its sandbox template first: see chat-jobs/README.md
cd graph-rag && uv run stage6_chat.py   # start Memgraph and run stages 1 to 5 first: see graph-rag/README.md
```

See each folder's README for arguments and output.

## Layout

```
.env.example        keys template (copy to .env, never committed)
docs/plans/         design and plan docs for each spike
single-agent/       spike 1
orchestrator/       spike 2
chat-jobs/          spike 3
graph-rag/          spike 4
```
