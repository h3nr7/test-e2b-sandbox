# orchestrator

The second spike ([H3N-277](https://linear.app/h3nr7/issue/H3N-277)). A main
agent splits one prompt into at most 3 research tasks and calls its
`delegate` tool once per task. Sub-agents run in parallel, each in its own E2B
sandbox, and return a structured report. The main agent answers only from the
reports.

Throwaway; not meant to be kept or extended. It shares no code with
`single-agent/`: the pieces it needs are copied in.

## Run

Keys come from the `.env` at the repo root (see the root README).

```
cd orchestrator
uv run main.py                         # default: two questions, two sub-agents
uv run main.py "<your prompt, naming the URLs to read>"
```

Output lines are tagged `[main]` or `[sub-N]` with seconds since the start,
so you can see the sub-agents overlap. Each run saves
`outputs/run-<timestamp>/` with `answer.md` and one `report-sub-N.json` per
sub-agent. The run exits with code 1 if any task failed, and 130 on Ctrl-C,
which kills every sandbox the run created.

Design: `../docs/plans/2026-12-05-orchestrator-subagents-design.md`.
