# Implementation Plan: E2B sandbox spike with a LangGraph agent

Design: [2026-12-04-e2b-sandbox-spike-design.md](./2026-12-04-e2b-sandbox-spike-design.md)
Linear: H3N-275

## Overview

A throwaway spike: one Python script in which a hand-built LangGraph agent, on
an OpenAI model, creates an E2B sandbox, runs bash in it to fetch a web page
and extract facts, writes a notes file, reads it back and answers a question.
The script copies the notes file to a local `outputs/` folder and kills the
sandbox. It exists to learn how E2B and LangGraph fit together, so both must
stay visible in the script.

## Global constraints

- Python 3.12, managed with `uv`. The folder is empty and is not a git
  repository; do not run `git init` unless the user asks.
- Dependencies: `langgraph`, `langchain`, `langchain-openai`, `e2b`,
  `python-dotenv`. Do not add `deepagents`, `langchain-e2b` or any prebuilt
  agent helper: the graph and the E2B calls are written by hand.
- `OPENAI_API_KEY` and `E2B_API_KEY` come from a local `.env`. `.env` is never
  committed and never printed.
- No automated tests. Success is judged by watching one run.
- A sandbox must never be left running when the script exits.
- The final answer must come from the notes file, not from the model's memory.

## Tasks

### 1. Build the spike script

**Linear:** H3N-275

**Status:** done 2026-12-04, not committed (no git repository). Checked: `uv run main.py` → exit 0 with all six lines in order; custom URL/question, missing keys, `ls /nope`, Ctrl-C, missing notes file and turn cap each run and read. Rulings recorded on H3N-275.

**Goal:** `uv run main.py` runs the agent end to end against a live web page
and leaves a notes file in `outputs/`, with every step printed.

**Files affected:**
- `main.py` (new)
- `pyproject.toml` (new)
- `.env.example` (new)
- `.gitignore` (new)
- `README.md` (new)

**What it does:**

- Command line: `uv run main.py [URL] [QUESTION]`. With no arguments it uses a
  built-in default URL and the question "What changed in the newest version?".
  The default URL is a plain-text release notes page for LangGraph, picked at
  build time for being readable with `curl`.
- Model: `langchain-openai`, with the model name read from `OPENAI_MODEL` and
  a current small GPT model as the default.
- Graph: a `StateGraph` with a model node and a tool node, looping until the
  model makes no tool call. This is the pattern in the current LangGraph
  quickstart. The loop is capped at 25 model turns, which is
  `recursion_limit=50` because each turn is a model step and a tool step.
- Tools, exactly three:
  - `create_sandbox()` calls `Sandbox.create(timeout=300)` and returns the
    sandbox ID. Called again, it returns the existing sandbox's ID.
  - `run_bash(command)` calls `sandbox.commands.run(...)` and returns stdout,
    stderr and the exit code as text.
  - `read_file(path)` calls `sandbox.files.read(...)` and returns the
    contents.
- Any tool result over 4,000 characters is cut to 4,000 and ends with a note
  that it was truncated.
- The system prompt tells the agent to: create a sandbox; fetch the URL to a
  file; use `grep`, `head` or similar and not print whole pages; write its
  findings to `/home/user/notes.md` through bash; read that file back with
  `read_file`; answer only from what the file says.
- Terminal output uses the line prefixes from the design: `[tool]`,
  `[answer]`, `[saved]`, `[sandbox]`.
- When the loop ends the script reads `/home/user/notes.md` from the sandbox
  and writes it to `outputs/notes-<YYYYMMDD-HHMM>.md`.
- The sandbox is killed in a `finally` block and the script prints
  `[sandbox] killed <id>`.
- `.env.example` lists `E2B_API_KEY`, `OPENAI_API_KEY` and `OPENAI_MODEL`.
  `.gitignore` covers `.env` and `outputs/`. `README.md` says how to set the
  keys and run it, and that the code is a throwaway spike.

**Acceptance criteria:**

- [ ] With both keys in `.env`, `uv run main.py` with no arguments exits with
      code 0 and prints, in this order: a `[tool] create_sandbox` line with a
      sandbox ID, at least one `[tool] run_bash` line showing the command and
      its exit code, a `[tool] read_file: /home/user/notes.md` line, an
      `[answer]` line, a `[saved] outputs/notes-<timestamp>.md` line, and a
      `[sandbox] killed <id>` line.
- [ ] The file named on the `[saved]` line exists locally after the run, and
      at least one fact in the `[answer]` line (such as a version number)
      appears both in that file and on the fetched page.
- [ ] `uv run main.py "<another url>" "<another question>"` fetches that URL
      and answers that question, not the defaults.
- [ ] With `E2B_API_KEY` or `OPENAI_API_KEY` missing, the script exits
      non-zero with a message naming the missing key, before any sandbox is
      created or any model call is made.
- [ ] A bash command that exits non-zero (for example `ls /nope`) appears as a
      `[tool] run_bash` line with its non-zero exit code, and the run carries
      on without a Python traceback.
- [ ] After pressing Ctrl-C during a run, the script still prints
      `[sandbox] killed <id>`, and the E2B dashboard shows no running sandbox
      from that run.
- [ ] If `/home/user/notes.md` does not exist when the loop ends, or the loop
      reaches 25 model turns, the script prints which of the two happened,
      exits non-zero, and still kills the sandbox. Check the first by
      temporarily pointing the script's notes path at a file the agent does
      not write.
- [ ] `main.py` imports nothing from `deepagents`, `langchain_e2b` or
      `langgraph.prebuilt`, and `.env` and `outputs/` are listed in
      `.gitignore`.

**Risk:** The E2B docs read for the design show only `stdout` on a command
result. Confirm `stderr`, the exit code field and the sandbox ID attribute
against the installed SDK. The SDK may raise an exception on a non-zero exit
instead of returning a result; if so, catch it in `run_bash` and return its
stdout, stderr and exit code to the agent.

**Risk:** The default URL or default model name may be out of date by build
time. Check both with one manual `curl` and one model call before fixing them
in the script.

## Later

A Docker backend for the same agent, chosen with a `--backend e2b|docker`
flag, is tracked separately as H3N-276. It is blocked by this plan's task and
is not part of it. Keep the three tools' names and arguments stable so the
second backend can sit behind them.
