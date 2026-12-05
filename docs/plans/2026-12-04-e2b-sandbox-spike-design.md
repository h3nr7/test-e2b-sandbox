# E2B sandbox spike with a LangGraph agent: design

Date: 2026-12-04
Status: approved
Size: small change
Linear: H3N-275
Project: Learnings
Builds on: none

## Intent

Find out first-hand how an E2B sandbox behaves when a LangGraph agent drives
it. This is a throwaway spike: the code is for learning and is not meant to be
kept or extended.

The test task is live docs research. The agent fetches a web page that is newer
than the model's own knowledge, extracts the facts that answer a question,
saves them to a notes file, reads that file back, and answers from it.

## Goals, non-goals, anti-goals

Goals:

- A LangGraph agent creates an E2B sandbox and runs bash commands in it.
- The agent gets information from a live web page that it could not have known.
- The agent saves its findings to a file and reads that file back to answer.
- The findings file is kept locally after the sandbox is gone.
- Every step of a run is visible in the terminal.

Non-goals:

- Automated tests.
- A separate second-run script that reads the saved file without a sandbox.
- The agent choosing its own URLs.
- Any web UI.

Anti-goals (these would make the spike a failure even if it runs):

- The E2B or LangGraph calls are hidden behind a framework, so nothing is
  learned about how they fit together.
- A sandbox is left running after the script exits.
- The final answer comes from the model's memory and not from the notes file.

## Constraints

- Python 3.12, managed with `uv`.
- LangGraph for the agent, with an OpenAI model.
- `OPENAI_API_KEY` and `E2B_API_KEY` come from a local `.env` file. Neither is
  set in the shell today. `.env` is never committed.
- The folder is empty and is not a git repository.

## Approaches

Three were presented.

- **A. Hand-built LangGraph graph with own E2B tools (picked).** A small
  `StateGraph` whose tools call the plain `e2b` SDK. The most code, about 100
  to 150 lines, but every E2B call and graph step is in the script.
- **B. Prebuilt agent loop with own E2B tools.** About half the code and the
  E2B calls stay visible, but the LangGraph wiring is hidden, and the prebuilt
  helpers have been renamed across recent versions.
- **C. Deep Agents with the E2B backend** (`deepagents` plus `langchain-e2b`,
  the route H3N-275 links to). About 30 lines and the tools come for free, but
  almost no LangGraph or E2B code is written, the run is noisier, and the docs
  only show it with Anthropic models.

A was picked because the request names LangGraph and the point is to test E2B
itself. A is the only approach where both are in plain sight.

## The design

### Files

- `main.py`: the whole spike.
- `pyproject.toml`: a `uv` project with `langgraph`, `langchain`,
  `langchain-openai`, `e2b` and `python-dotenv`.
- `.env.example`: the two key names, plus `OPENAI_MODEL`.
- `.gitignore`: `.env` and `outputs/`.
- `README.md`: how to set the keys and run it.

### Tools

| Tool | What it does |
|------|--------------|
| `create_sandbox()` | Starts an E2B sandbox with `Sandbox.create(timeout=300)` and returns its ID. |
| `run_bash(command)` | Runs the command with `sandbox.commands.run(...)` and returns stdout, stderr and the exit code. |
| `read_file(path)` | Returns the file's contents with `sandbox.files.read(...)`. |

### Flow

1. The script loads `.env` and reads a URL and a question from the command
   line. With no arguments it uses the built-in default.
2. A `StateGraph` loops between a model node and a tool node until the model
   stops calling tools. This is the pattern in the current LangGraph
   quickstart.
3. The system prompt tells the agent to create a sandbox, fetch the URL,
   extract what answers the question, write its notes to
   `/home/user/notes.md`, read that file back, and answer from it.
4. When the loop ends, the script prints the answer, copies
   `/home/user/notes.md` to `outputs/notes-<timestamp>.md`, and kills the
   sandbox.

### What the user sees

```
$ uv run main.py "<url>" "<question>"
[tool] create_sandbox -> sbx_abc123
[tool] run_bash: curl -sL <url> -o page.html      exit 0
[tool] run_bash: grep -i "release" page.html | head
[tool] run_bash: cat > /home/user/notes.md <<'EOF' ...
[tool] read_file: /home/user/notes.md
[answer] The newest version is ...
[saved] outputs/notes-20261204-2310.md
[sandbox] killed sbx_abc123
```

### Errors and edge cases

- A missing API key stops the script before anything starts, naming the key.
- `run_bash` or `read_file` before `create_sandbox` returns a message telling
  the agent to create a sandbox first.
- A second `create_sandbox` call returns the existing sandbox, so only one
  ever runs.
- A command that exits non-zero is returned to the agent as its result, not
  raised, so the agent can retry.
- If the notes file is missing when the loop ends, the script says so and
  exits with a non-zero code.
- The sandbox is killed in a `finally` block, so it is closed after a crash or
  Ctrl-C as well.

## Decisions

Made by the user:

- The task is live docs research.
- It is a spike, recorded in the H3nr7 team by reusing and retitling H3N-275.
- The model provider is OpenAI.
- The notes file is written and read back in the sandbox in the same run, and
  also copied to a local `outputs/` folder.
- The URL and question are command-line arguments, with a built-in default.
- Success is judged by watching one run. No automated tests.
- Approach A, the hand-built graph.
- The agent creates the sandbox itself, through a `create_sandbox` tool.

Calls made by Claude, shown to the user with the design:

- Tool output is cut to about 4,000 characters, and the prompt tells the agent
  to save pages to a file and use `grep` or `head`, so a large page cannot
  flood the model.
- The agent writes notes through bash. There is no `write_file` tool.
- The loop stops after 25 steps. The sandbox timeout is 5 minutes.
- The OpenAI model name comes from `OPENAI_MODEL`, with a current small GPT
  model as the default.
- The default URL is a plain-text release notes page for LangGraph, chosen at
  build time for being readable with `curl`.

## How we know it works

One run of `uv run main.py` with the default arguments shows:

- a `create_sandbox` call, then bash commands with their output and exit
  codes, printed step by step
- a `read_file` call on `/home/user/notes.md` before the answer
- a final answer that quotes facts found on the page
- the notes file in `outputs/`
- a line confirming the sandbox was killed

## Left to the builder

- The exact default URL, and the default OpenAI model name, checked against
  what is current at build time.
- The wording of the system prompt.
- The fields on the E2B command result. The docs pages read for this design
  show `stdout` only, so confirm `stderr` and `exit_code` against the
  installed SDK, and how a non-zero exit is reported.
- Whether to run `git init`. The folder is not a repository, and the user has
  not asked for one.
