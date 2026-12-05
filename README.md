# E2B sandbox spike

A throwaway spike (Linear H3N-275). A hand-built LangGraph agent on an OpenAI
model creates an E2B sandbox, fetches a web page with bash, writes what it
finds to `/home/user/notes.md`, reads that file back and answers from it. The
notes file is copied to `outputs/` and the sandbox is always killed.

Not meant to be kept or extended.

## Run

1. `cp .env.example .env` and set `E2B_API_KEY` and `OPENAI_API_KEY`.
   `OPENAI_MODEL` is optional (default `gpt-5.4-mini`).
2. `uv run main.py` for the default: the LangGraph releases feed and
   "What changed in the newest version?".
3. Or `uv run main.py "<url>" "<question>"`.

Design and plan: `docs/plans/2026-12-04-e2b-sandbox-spike-*.md`.
