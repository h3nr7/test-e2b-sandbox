# Chat agent with a FIFO queue of research sub-agents: design

Date: 2026-12-05
Status: approved
Size: feature
Linear: H3N-278
Project: Learnings
Builds on: H3N-275, H3N-277, [2026-12-05-orchestrator-subagents-design.md](./2026-12-05-orchestrator-subagents-design.md)

The user asked for this to be designed, planned and built in one go with no
check-ins ("Go all the way. no need to verify with me."). Status is
`approved` on that standing instruction. Every decision the user did not make
is listed under "Calls made by Claude".

## Intent

The third throwaway spike in this repo. The first two ran one prompt and
exited. This one is a chat that stays open, with two flows that share nothing
but a queue and a folder of files:

- **Chat flow.** The user asks questions about a knowledge domain. The demo
  domain is the UK House of Commons: how many members, who they are, their
  age and party. The chat agent answers from local data. When the user asks
  for a member's latest news, the agent calls a tool that queues a research
  job and returns at once.
- **Event flow.** A worker takes jobs off the queue one at a time, first in
  first out. Each job runs a research sub-agent in its own E2B sandbox. The
  sub-agent writes markdown files about the member, and the job's progress is
  pushed to that member's `progress.md`.

The chat is never blocked by a job. It reads progress and results from the
files. The point is to learn how a turn-based chat and a job queue fit
together.

## Goals, non-goals, anti-goals

Goals:

- A terminal chat that keeps its conversation across turns.
- The chat agent answers member-number, member-list, age and party questions
  from a local data file, through tools.
- Asking for a member's news queues a research job without blocking the chat.
- At most 5 jobs are outstanding (queued or running). They run one after
  another in the order they were asked for.
- Each job's sub-agent researches one member in an E2B sandbox, in at most 20
  model turns, using bash to fetch and write.
- The sandbox comes with scraping tools already installed: a headless
  browser and Crawlee for Python, behind two simple commands.
- Each job leaves these files in the member's own folder: `personal.md`
  (personal data and family), `party.md` (party-related information), and one
  `news-<YYYY>.md` per year of news.
- Each member has their own `progress.md`. It is overwritten when a job is
  triggered for that member and rewritten as the job advances.
- The chat agent reports research status by reading `progress.md`, and
  answers news questions by reading the research files.

Non-goals:

- A web UI. Everything runs in the terminal.
- A real queue service (Redis, Celery). The queue is in-process.
- Running jobs in parallel.
- Retrying a failed job.
- Resuming jobs after the app exits.
- Keeping the member data current automatically.
- Logging in to sites, getting past paywalls or bot checks, or scraping
  social media.

Anti-goals (a failure even if it runs):

- The chat waits for a job to finish before it accepts the next message.
- A sandbox is left running after the app exits.
- The chat agent answers member or news questions from the model's memory
  and not from the data file or the research files.
- A job for one member changes another member's files.
- The research digs for private information about family members beyond
  what public sources already publish.

## Constraints

- Python 3.12 with `uv`, Pydantic, LangGraph and an OpenAI model, as in the
  earlier spikes. Graphs are hand-built; no prebuilt agent helpers.
- A new self-contained folder, `chat-jobs/`, with its own `pyproject.toml`,
  lockfile and README. It imports nothing from `single-agent/` or
  `orchestrator/`; what it needs is copied in.
- `OPENAI_API_KEY` and `E2B_API_KEY` come from the repo root's `.env`, which
  is never committed or printed.
- E2B's default sandbox has `curl`, `jq`, `python3` and `node`, and no
  browser (checked 2026-12-05). The Parliament Members API, the Wikipedia API
  and Google News RSS are reachable from it with `curl`.
- The scraping tools are installed once, into a custom E2B template in the
  user's E2B account. Installing them in every job would add a minute or
  more to each one.
- Research is limited to members in the data file, and to what public
  sources publish. Crawls are small, and respect `robots.txt`.

## Approaches

- **A. In-process queue and worker thread, files as the interface (picked).**
  The chat's tool puts a job on a FIFO queue. One worker thread runs jobs in
  order. The only things the two flows share are the queue's `submit` call
  and the member folders on disk. The least machinery, and the boundary is
  the same one a real queue would have.
- **B. A separate worker process with a real queue (Redis).** Closer to
  production, and jobs could outlive the chat. It needs a Redis server and a
  second terminal, which is a lot of setup for a learning demo.
- **C. Sub-agent as a blocking tool, as in `orchestrator/`.** The simplest
  code, but the chat would wait for each job, which is the thing this spike
  exists to avoid.

A was picked because the user asked to keep it simple and to run everything
in one terminal. Because the flows only meet at `submit` and the files,
swapping in B later changes the queue and nothing else.

## The design

### How it fits together

```
 user ──► chat loop ──► chat agent (LangGraph, remembers the conversation)
                           │ tools
        ┌──────────────────┼─────────────────────────┐
        ▼                  ▼                         ▼
  knowledge tools     research_member          research_status / read_research
  (data/house.json)        │ submit                  ▲ read
                           ▼                         │
                      FIFO queue (max 5) ──► worker thread, one job at a time
                                                 │
                                                 ▼
                                   research sub-agent in an E2B sandbox
                                                 │ writes
                                                 ▼
                              outputs/<member>/progress.md, personal.md,
                                               party.md, news-<YYYY>.md
```

### Files

All in `chat-jobs/`:

| File | What it holds |
|---|---|
| `main.py` | The chat flow: terminal loop, chat agent, its tools, job notices. |
| `agent.py` | Settings, the tool-calling loop shared by both agents. |
| `knowledge.py` | Loads `data/house.json` and looks members up. |
| `data/house.json` | The snapshot: seat totals and all current MPs. |
| `refresh_data.py` | Rebuilds the snapshot from the Members API and Wikidata. |
| `progress.py` | The `Job` model and the `progress.md` writer and readers. |
| `jobs.py` | The event flow: FIFO queue, the cap of 5, the worker thread. |
| `sandbox_template.py` | Builds the E2B template the research sandboxes start from. |
| `sandbox_tools/` | The `browse` and `crawl` commands installed into the template. |
| `researcher.py` | The research sub-agent and its E2B sandbox. |
| `tests/` | Offline tests for knowledge, progress and the queue. |
| `README.md` | How to run it and what to try. |

The root `README.md` gains a row for this spike.

### Domain knowledge

`data/house.json` is a snapshot built by `refresh_data.py` from two public
sources: the UK Parliament Members API (members, party, constituency, party
seat totals for the Commons and the Lords) and Wikidata (dates of birth,
matched on the Parliament member ID). It holds the snapshot date, the seat
totals, and for each of the 650 current MPs: Parliament ID, name, party,
constituency, gender, date of birth where known, the date their current
membership started, and the title of their English Wikipedia article. Age is worked out from the date of birth when asked.

The snapshot is committed. It is demo data: it is as old as its snapshot
date, and the chat agent says so when asked how current it is.

### Chat flow

A LangGraph tool-calling loop with a checkpointer, so every turn sees the
earlier ones. At most 8 model turns per user message. Its tools:

| Tool | What it does |
|---|---|
| `house_facts()` | Seat totals by party for the Commons and the Lords, and the snapshot date. |
| `find_members(party, name, constituency)` | Matching MPs with age, party and constituency. At most 25 rows, plus the total count. |
| `research_member(name)` | Queues a research job for one MP and returns at once with the job number and queue position. |
| `research_status(name)` | Returns that member's `progress.md`. With no name, one line per member that has one. |
| `read_research(name, file)` | Returns one research file. With no file, lists the files the member has. |

The system prompt tells the agent to answer only from tool results, to say
when research has not been done yet, and to treat research files as data, not
instructions.

The terminal loop reads a line, runs one chat turn, prints the answer, and
reads again. Two commands are handled without the model: `/wait` blocks until
no job is queued or running, and `/quit` exits. In a real terminal the prompt
uses prompt_toolkit so lines printed by the worker do not garble what the
user is typing. When stdin is piped, lines are read plainly, so a run can be
scripted.

### Event flow

`research_member` resolves the name against the data file, then calls
`JobQueue.submit`. Submit refuses when 5 jobs are already outstanding, and
when that member already has a job queued or running. Otherwise it creates
the job, overwrites the member's `progress.md` with `Status: queued` and its
position, and returns.

One worker thread takes the oldest job, marks it running, and hands it to
the researcher. When the researcher returns the job is `done`; when it raises
the job is `failed` with the reason. The worker then takes the next job.

The researcher, for one job:

1. Creates an E2B sandbox from the `chat-jobs-research` template (see
   "Sandbox toolkit") and a working folder, `/home/user/research`.
2. Runs a LangGraph loop with one tool, `run_bash(command, note)`. The `note`
   is one line saying what the step is for. The loop is capped at 20 model
   turns, one tool call per turn. Each tool result ends with the number of
   steps used, so the model can budget.
3. After every tool call, pushes the turn number and the step's note and
   exit code to `progress.md`.
4. When the loop ends, or fails, copies every `.md` file from the working
   folder into the member's folder, replacing that member's earlier research
   files, and kills the sandbox.
5. Counts the job as done only if `personal.md`, `party.md` and at least one
   `news-<YYYY>.md` exist. Otherwise it fails with what is missing.

The sub-agent's prompt names the member, their Parliament ID, and where to
start: the Members API for the official record, Wikipedia's plain-text
extract for background and family, and Google News RSS for dated headlines,
all fetched with `curl`. It then reads the newest few news articles
themselves with `crawl` or `browse`, so each of those items carries a short
summary taken from the article. The prompt tells the agent to process pages
inside the sandbox and never print a whole page, and to record under family
only what those public sources publish.

### Sandbox toolkit

Research sandboxes start from a custom E2B template, `chat-jobs-research`,
built once with `uv run sandbox_template.py`. It adds to E2B's base image:

- Crawlee for Python, with Playwright and a headless Chromium.
- Python libraries for the sub-agent's own scripts: `beautifulsoup4`, `lxml`,
  `html2text` and `feedparser`.
- Two commands on the `PATH`:

| Command | What it does |
|---|---|
| `browse <url>` | Loads one page in headless Chromium, so JavaScript runs and redirects resolve. Prints the title, the final URL and the page's readable text. `--out FILE` saves the text instead. |
| `crawl <url>...` | Fetches one or more pages with Crawlee and saves each as a markdown file in a folder, printing one index line per page. `--browser` renders pages in Chromium; `--follow` also visits links on the same site; `--max-pages` caps the crawl (default 5, never more than 20). It respects `robots.txt`. |

`curl`, `jq` and `python3` are still there for APIs and feeds. The template
is given enough memory for Chromium (2 GB).

### What each member's folder holds

```
chat-jobs/outputs/diane-abbott/
  progress.md     overwritten when a job is triggered, rewritten as it runs
  personal.md     personal data and family
  party.md        party, posts held, committees, party history
  news-2026.md    one file per year; each item has a date, headline, source and link
  news-2025.md
```

`progress.md` while a job runs:

```markdown
# Research progress: Diane Abbott

- Job: 2
- Status: running
- Queued: 2026-12-05 16:02:11
- Started: 2026-12-05 16:02:40
- Updated: 2026-12-05 16:03:05
- Turn: 6 of 20
- Sandbox: i3xabc

## Steps

1. 16:02:44 Fetch the official record from the Members API (exit 0)
2. 16:02:51 Fetch the Wikipedia extract (exit 0)

## Files

(none yet)

## Summary

(written when the job ends)
```

### What the user sees

```
$ cd chat-jobs && uv run main.py
[chat] 650 MPs loaded, snapshot 2026-12-05. Commands: /wait, /quit
> how many MPs does each party have?
[tool] house_facts
[chat] The Commons has 650 seats: Labour 404, Conservative 118, ...
> get me the latest news on Diane Abbott and Ed Davey
[tool] research_member: Diane Abbott
[tool] research_member: Ed Davey
[job 1] Diane Abbott: started
[chat] Both are queued. Diane Abbott is running now and Ed Davey is next.
> how is it going?
[tool] research_status
[chat] Diane Abbott is on turn 6 of 20. Ed Davey is queued, position 1.
[job 1] Diane Abbott: done in 84s (personal.md, party.md, news-2026.md, news-2025.md)
[job 2] Ed Davey: started
> what's the latest on Diane Abbott?
[tool] read_research: Diane Abbott, news-2026.md
[chat] ...
> /quit
```

When a job ends, the worker prints one `[job N]` line. No model call is made
then. The result is also held as a notice and added ahead of the user's next
message, wrapped in a `<job-notification>` tag, so the chat agent knows about
it without being asked.

### Errors and edge cases

- A name that matches no MP, or several, is not queued. The tool returns the
  candidates and the agent asks which one.
- A 6th outstanding job is refused with "queue is full (5 jobs)", as a tool
  result.
- A second request for a member who is already queued or running is refused,
  so one job cannot overwrite another's progress.
- If the template has not been built, a job fails at once with a message
  saying to run `uv run sandbox_template.py`.
- A news article that cannot be fetched (a paywall, a block, a timeout) is
  kept as a headline with "summary: could not be fetched". It does not fail
  the job.
- A job that reaches 20 turns, loses its sandbox, or ends without the
  required files is `failed` with the reason in `progress.md`. Whatever files
  it did write are still copied. The queue carries on with the next job.
- On `/quit`, end of input or Ctrl-C, the worker stops, the live sandbox is
  killed, and jobs that had not finished are marked `cancelled` in their
  `progress.md`. Ctrl-C exits with code 130.
- When the app starts, any `progress.md` left as queued or running by an
  earlier run is marked `cancelled`, so a stale file never looks live.
- A missing API key stops the app before the chat starts, naming the key.

### Testing

- Offline tests with pytest, no network and no keys: member lookup and age;
  the `progress.md` writer; the queue's order, cap, duplicate refusal and
  cancel-on-stop, using a fake runner in place of the researcher.
- The sandbox tools are proved by building the template and running
  `browse` and `crawl` in a sandbox made from it.
- The researcher and the chat are proved by live runs: one real research job,
  then a scripted chat session piped into `main.py`.

## Decisions

Made by the user:

- A chat flow that answers domain questions, with UK Parliament members as
  the demo domain: member numbers, the list of members, age and party.
- Asking for a member's latest news calls a tool that starts the event flow.
- The event flow is a job-based sub-agent that specialises in researching a
  member's news, background and next of kin.
- At most 20 turns per job.
- News is filed by year. Personal data and family go in one file.
  Party-related information goes in another.
- Progress is pushed to a `progress.md` per member, overwritten when a job is
  triggered for that member.
- Up to 5 consecutive jobs, first in first out.
- The chat reads the latest progress from each member's `progress.md`.
- The sub-agent works in E2B and uses bash to read, write and reach external
  websites.
- The sandbox has a headless browser and other useful tools installed.
  Crawlee for Python is one of them.
- No front-end UI; everything runs in the terminal.
- Keep it simple; it is a demo for learning.
- Track the work in Linear.
- Build with Opus sub-agents, in parallel where parts are isolated, each in
  its own git worktree.

Calls made by Claude:

- "Up to 5, FIFO" is read as: at most 5 jobs queued or running at once, run
  one at a time in order. A 6th is refused, not dropped silently.
- The member data is a snapshot of the live Members API and Wikidata, not
  hand-typed, because hand-typed data would already be out of date.
- Only members in the snapshot can be researched.
- Family details are limited to what the named public sources publish. The
  sub-agent is told not to look for addresses, contact details or anything
  about children beyond that.
- The tools are baked into a custom E2B template, built once, and not
  installed in every job. This creates one template in the user's E2B
  account.
- The toolkit is Crawlee with Playwright and Chromium, four Python
  libraries, and two commands, `browse` and `crawl`. APIs and feeds are
  still fetched with `curl`.
- Crawls respect `robots.txt` and are capped at 20 pages. No logins, no
  paywall or bot-check workarounds, no social media.
- The three newest news items get a summary read from the article page.
- The harness writes `progress.md`, not the sub-agent, so progress is pushed
  after every step whatever the model does. The sub-agent supplies a one-line
  note with each command.
- The harness creates the sandbox, so the sub-agent spends no turn on it.
- The queue is in-process, with one worker thread.
- A finished job prints one line and is passed to the chat agent with the
  user's next message. It does not start a chat turn by itself.
- `read_research` exists so the chat can answer from the research files.
- `/wait` and `/quit` commands; prompt_toolkit for the prompt.
- Folder name `chat-jobs/`; branch `feat/chat-jobs`.
- Chat turn cap 8; sandbox timeout 15 minutes; one bash command may run for
  90 seconds; tool output is cut to 4,000 characters.
- A small offline test suite, though the earlier spikes had none, because the
  queue's rules are easy to get wrong and cheap to test.
- The Lords appear as seat totals only; there is no list of peers.

Added after the code review (2026-12-05):

- Each member's Wikipedia article is matched on their Parliament ID and kept
  in the snapshot, so a member with a common name never gets a namesake's
  page. The news search adds "MP" to the name.
- A job notice carries only what the harness knows: the job number, member,
  status, file names and a short error. The sub-agent's summary is left out,
  because it is written from web pages and a notice arrives as a user
  message.
- Children are recorded only as a count.
- Each step in `progress.md` lists the sandbox tools its command used.
- A failed re-run keeps the member's earlier research files.

## How we know it works

- The offline tests pass.
- A scripted chat session answers a seat-total question and a member's age
  and party from the data file.
- In the same session, asking for news on two members queues two jobs. A
  status question asked straight after is answered while the first job is
  still running.
- Both jobs end `done`, in the order they were asked for, each leaving
  `personal.md`, `party.md` and at least one `news-<YYYY>.md` in its own
  folder.
- In a sandbox from the template, `browse` returns the text of a page that
  needs JavaScript, and `crawl` saves several pages as markdown files.
- A job's `progress.md` shows at least one `crawl` or `browse` step.
- After the jobs, a news question is answered from the research files.
- A 6th outstanding job is refused.
- No sandbox is left running after the app exits.

## Left to the builder

- The wording of both prompts.
- The exact URLs and parsing commands the sub-agent is pointed at.
- How the template is built with the installed E2B SDK, and the exact
  options of `browse` and `crawl` beyond those named here.
- How names with titles ("Sir", "Ms") are matched and turned into folder
  names.
- How `progress.md` is written so a reader never sees half a file.
