# single-agent

The first spike ([H3N-275](https://linear.app/h3nr7/issue/H3N-275)). One
hand-built LangGraph agent loop on an OpenAI model creates an E2B sandbox,
fetches a web page with bash, writes what it finds to `/home/user/notes.md`,
reads that file back and answers from it. The notes file is copied to
`outputs/` and the sandbox is always killed.

Throwaway; not meant to be kept or extended.

## Run

Keys come from the `.env` at the repo root (see the root README).

```
cd single-agent
uv run main.py                         # default: LangGraph releases feed, "What changed in the newest version?"
uv run main.py "<url>" "<question>"
```

Each run prints every tool call with its exit code, the answer, the saved
file (`outputs/notes-<timestamp>.md`) and the killed sandbox ID.

Design and plan: `../docs/plans/2026-12-04-e2b-sandbox-spike-*.md`.
