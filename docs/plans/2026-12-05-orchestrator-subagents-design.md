# Orchestrator agent with parallel sandbox sub-agents: design

Date: 2026-12-05
Status: approved
Size: small change
Linear: to be created (team H3nr7, related to H3N-275)
Project: Learnings
Builds on: H3N-275, [2026-12-04-e2b-sandbox-spike-design.md](./2026-12-04-e2b-sandbox-spike-design.md)

## Intent

The first spike (H3N-275, `main.py`) is a single agent loop. This second
throwaway spike tries the agent-with-sub-agents pattern: a main agent
orchestrates, and sub-agents each perform one specific task in their own E2B
sandbox and report back. When a prompt holds several questions, the main
agent runs sub-agents in parallel and combines their reports into one answer.

## Goals, non-goals, anti-goals

Goals:

- One free-text prompt in; the main agent splits it into at most 3 tasks.
- The main agent itself decides to delegate, through a tool.
- Sub-agents for one prompt run in parallel, each in its own E2B sandbox.
- Each sub-agent returns a structured report when done.
- The main agent's answer is built from the reports.
- Every run is saved to its own folder under `outputs/`.

Non-goals:

- Automated tests.
- Retrying a failed task.
- The Docker backend (H3N-276).
- Streaming.
- Changing `main.py`.

Anti-goals (a failure even if it runs):

- The sub-agents run one after another when they could have run together, and
  nothing in the output shows it.
- A sandbox is left running after the script exits.
- The final answer uses facts not found in any report, or hides that a task
  failed.

## Constraints

- Python 3.12 with `uv`, Pydantic, LangGraph and an OpenAI model, as in H3N-275.
- `OPENAI_API_KEY` and `E2B_API_KEY` from `.env`.
- At most 3 sub-agents per run, all in parallel.
- Work happens on the branch `feat/orchestrator-subagents`.

## Approaches

- **B. Sub-agent as a tool of the main agent (picked).** The main agent is a
  tool-calling loop with a `delegate(question, url)` tool. Each call runs a
  sub-agent. Calls made in the same turn run in parallel threads. It is a real
  orchestrating agent, the pattern Claude Code and Deep Agents use.
  Parallelism relies on the model batching its `delegate` calls in one turn,
  which OpenAI models normally do for independent tasks.
- **A. Fixed pipeline.** A planner node splits the prompt, LangGraph's `Send`
  runs one sub-agent per task, and a combiner node writes the answer.
  Parallelism and the cap are guaranteed, but the graph delegates, not the
  agent.
- **C. Deep Agents' built-in sub-agents (dropped).** The least code, but the
  delegation is hidden, and its sub-agents share one backend, which works
  against one sandbox per sub-agent.

B was picked because the user wants a main agent that orchestrates and
triggers sub-agents for specific tasks; only B has the agent make that call.

## The design

### Files

- `orchestrator.py` (new). It imports `load_settings`, `BashResult` and
  `truncate` from `main.py`.
- `README.md`: a short section on running the orchestrator.
- `main.py` is not changed.

### Main agent

- A LangGraph `StateGraph` tool-calling loop with one tool,
  `delegate(question: str, url: str)`.
- The prompt tells it to split the user's prompt into at most 3 independent
  tasks, call `delegate` for all of them in the same turn, and answer only
  from the reports, naming any task that failed.
- Its tool node runs all `delegate` calls of one turn at the same time, in a
  thread pool.
- A 4th `delegate` call in one run is refused with the message "limit of 3
  sub-agents reached", returned to the main agent as the tool result.
- At most 6 main-agent turns.

### Sub-agent

- The same three tools and loop as `main.py` (`create_sandbox`, `run_bash`,
  `read_file`), in its own E2B sandbox, writing to `/home/user/notes.md`.
- At most 15 turns.
- When its loop ends, one more model call fills in the report. The `notes`
  field is the notes file copied verbatim by the script, not written by the
  model.
- It kills its sandbox before returning the report.

```
SubAgentReport
  name:    sub-1
  task:    "Latest e2b version?"
  url:     https://pypi.org/pypi/e2b/json
  status:  done | failed
  answer:  "2.67.1, released 2026-11-30"
  facts:   ["version 2.67.1", "released 2026-11-30"]
  notes:   <contents of /home/user/notes.md>
  error:   null | "reached 15 turns" | "notes file missing" | ...
  seconds: 8.7
```

### What the user sees

Every line is tagged with who printed it and the seconds since the run began,
so the overlap is visible.

```
$ uv run orchestrator.py "Latest e2b version on https://pypi.org/pypi/e2b/json, and what changed in the newest langgraph on https://github.com/langchain-ai/langgraph/releases.atom?"
[main  +1.8s] delegate sub-1: Latest e2b version?  (pypi.org)
[main  +1.8s] delegate sub-2: What changed in the newest langgraph?  (github.com)
[sub-1 +2.4s] create_sandbox -> i7x...
[sub-2 +2.5s] create_sandbox -> iq3...
[sub-1 +3.9s] run_bash: curl -sL ...      exit 0
[sub-2 +4.1s] run_bash: curl -sL ...      exit 0
[sub-1 +9.0s] report: done, 2.67.1 released 2026-11-30   (sandbox killed)
[sub-2 +11.2s] report: done, langgraph 1.2.25 ...         (sandbox killed)
[answer] ...
[saved] outputs/run-20261205-031500/  (answer.md, report-sub-1.json, report-sub-2.json)
[run] 2 of 2 tasks done
```

### Saved files

Each run writes `outputs/run-<YYYYMMDD-HHMMSS>/` with `answer.md` and one
`report-<name>.json` per sub-agent.

### Errors and edge cases

- A sub-agent that raises, reaches its turn cap or leaves no notes file
  returns a `failed` report with the reason, and its sandbox is still killed.
  The main agent answers with the rest and names the failed task. The run
  exits with code 1.
- If the main agent never delegates, the script prints an error and exits
  with code 1.
- On Ctrl-C, every sandbox still running is killed from a shared list, and
  the run exits with code 130.
- A missing API key stops the run before anything starts, as in `main.py`.

## Decisions

Made by the user:

- The main agent orchestrates: it splits, delegates and combines.
- Several questions run on sub-agents in parallel, then are combined.
- One sandbox per sub-agent.
- Sub-agents return a structured report.
- One free-text prompt; the main agent does the splitting.
- On a failed sub-agent, answer with what succeeded, name the failure, and
  exit with an error.
- Each run saves a folder with the reports as JSON and the answer as markdown.
- Up to 3 sub-agents, all in parallel.
- Success is judged by watching runs; no automated tests.
- Approach B, sub-agent as a tool.
- Work on a feature branch.

Calls made by Claude, shown with the design:

- Sub-agent turn cap 15; main agent turn cap 6.
- Both agents use the same model, from `OPENAI_MODEL`.
- Sandbox timeout 5 minutes.
- A refused 4th `delegate` call is a tool result, not an exception.
- Branch name `feat/orchestrator-subagents`.

## How we know it works

- A two-question prompt shows each sub-agent's steps tagged `[sub-1]` and
  `[sub-2]`, with times showing that their work overlapped, both reports, a
  combined answer and the run folder.
- A run where one URL is bad gives a partial answer that names the failed
  task, and exits with code 1.
- No sandbox is left running after either run.

## Left to the builder

- The exact wording of both prompts.
- How the shared sandbox list is guarded across threads.
- How printing from several threads is kept to whole lines.
