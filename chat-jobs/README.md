# chat-jobs

The third spike ([H3N-278](https://linear.app/h3nr7/issue/H3N-278)). A
terminal chat about UK MPs that stays open, and a queue of research jobs that
runs behind it. Asking for a member's news queues a job and the chat carries
on at once; each job is a sub-agent in its own E2B sandbox that writes
markdown files about the member. The point is to see how a turn-based chat
and a job queue fit together.

Throwaway; not meant to be kept or extended. It shares no code with
`single-agent/` or `orchestrator/`: the pieces it needs are copied in.

## Two flows, and where they meet

```mermaid
flowchart TD
    user(["You, in the terminal"])

    subgraph chat["Chat flow: main.py"]
        agent["Chat agent<br/>LangGraph loop, 8 turns per message"]
        facts["house_facts<br/>find_members"]
        submit["research_member"]
        read["research_status<br/>read_research"]
    end

    subgraph event["Event flow: jobs.py, researcher.py"]
        queue["FIFO queue<br/>5 jobs at most, one per member"]
        worker["Worker thread<br/>one job at a time"]
        researcher["Research sub-agent<br/>20 turns, one tool: run_bash"]
        sandbox["E2B sandbox<br/>curl, jq, python3, browse, crawl"]
    end

    snapshot[("data/house.json<br/>snapshot of the Commons")]
    files[("outputs/member/<br/>progress.md, personal.md,<br/>party.md, news-YYYY.md")]
    notice[/"Job notice"/]

    user -->|message| agent
    agent -->|answer| user
    agent --> facts
    agent --> submit
    agent --> read
    facts -->|reads| snapshot
    submit -->|"queue.submit(), returns at once"| queue
    queue -->|oldest first| worker
    worker -->|runs| researcher
    researcher <-->|commands and output| sandbox
    worker -->|progress.md| files
    researcher -->|research files| files
    read -->|reads| files
    worker -->|job ends| notice
    notice -.->|sent with your next message| agent
```

The dotted arrow is the only way a finished job reaches the chat agent: the
notice waits until you next send a message.

- **Chat flow** (`main.py`). A LangGraph tool-calling loop with a
  checkpointer, so it remembers the conversation; at most 8 model turns per
  message. It answers from `data/house.json`, a committed snapshot of the
  House of Commons, through five tools: `house_facts`, `find_members`,
  `research_member`, `research_status` and `read_research`.
- **Event flow** (`jobs.py`, `researcher.py`). A first-in-first-out queue
  with one worker thread. At most 5 jobs are queued or running; a 6th is
  refused. Each job runs a research sub-agent in an E2B sandbox, in at most 20
  model turns, with one tool: `run_bash`.

They share only two things: `queue.submit(...)`, which `research_member`
calls and which returns at once, and the files in `outputs/<member>/`, which
the job writes and the chat reads. When a job ends, the worker prints one
`[job N]` line and leaves a notice; the notice is handed to the chat agent,
wrapped in `<job-notification>`, ahead of your next message. No model call is
made when a job ends. The notice carries only what the harness made (job
number, member, status, file names, and the error cut to 200 characters),
never the sub-agent's summary, which was written from web pages; the chat
agent reads the files with `read_research` for content. Asked about a
member's news or background, it reads the existing files first and queues new
research only if there are none or you ask for fresh research.

## Run

Keys come from the `.env` at the repo root (see the root README). Build the
sandbox template once (see "Sandbox toolkit"), then:

```
cd chat-jobs
uv run main.py
```

Commands: `/wait` blocks until no job is queued or running; `/quit` (or
Ctrl-D) stops the queue, kills the live sandbox, marks unfinished jobs
cancelled, and exits 0. Ctrl-C does the same and exits 130; any other error
that ends the chat also shuts down first, then exits 1. If the running job
does not stop within 15 seconds (e.g. stuck in a model call), its
`progress.md` is marked cancelled anyway. Piped input works
too, one message per line, so a session can be scripted:

```
printf 'how many MPs does each party have?\n/quit\n' | uv run main.py
```

## A session to try

```
how many MPs does each party have?
how old is Diane Abbott, and which party is she in?
get me the latest news on Diane Abbott and Ed Davey
how is the research going?
/wait
what's the latest on Ed Davey?
/quit
```

Output lines are tagged: `[tool] <name>: <args>` for each tool call,
`[chat]` for answers, `[job N] <member>: <status>` from the worker (started,
done with the time taken and the files, failed with the error, cancelled).

## What each job writes

```
outputs/diane-abbott/
  progress.md     overwritten when the job is queued, rewritten as it runs
  personal.md     personal data and family
  party.md        party, posts held, committees, party history
  news-2026.md    one file per year; each item has a date, headline, source and link
```

`progress.md` holds the job's status (queued with its position, running,
done, failed or cancelled), the turn count out of 20, the sandbox ID, one
numbered step per command with its note, exit code and the sandbox tools it
used, the files and the summary. A step reads like
`4. 16:49:42 Fetch article texts for the three newest news links (exit 0; tools: python3, browse)`;
`(not run)` means the tool call was refused before it ran (bad arguments),
`(sandbox gone)` that the sandbox had stopped. The harness writes it, not the
sub-agent. When the app starts, any `progress.md` an earlier run left queued
or running is marked cancelled.

The 20 turns are model calls, and the final reply is one of them, so a job
has at most 19 commands; each command's output tells the sub-agent how many
it has left. A re-run that writes no files leaves the member's earlier
research in place.

## Sandbox toolkit

Research sandboxes start from a custom E2B template, `chat-jobs-research`,
built once into your E2B account. To use another name, set `E2B_TEMPLATE` as
an environment variable (e.g. `E2B_TEMPLATE=my-template uv run main.py`): it
is read when the code is imported, before `.env` is loaded, so putting it in
`.env` has no effect.

```
uv run sandbox_template.py           # build or rebuild the template
uv run sandbox_template.py --check   # start a sandbox from it and self-check the tools
```

It adds to E2B's base image Crawlee for Python with Playwright and a headless
Chromium, the libraries `beautifulsoup4`, `lxml`, `html2text` and
`feedparser`, 2 GB of memory, and two commands on the `PATH`:

| Command | What it does |
|---|---|
| `browse <url>` | Loads one page in headless Chromium, so JavaScript runs and redirects resolve. Prints the title, the final URL and the page's readable text. `--out FILE` saves the text instead; `--max-chars N` caps the text (default 6000). Gives up after 45 s. |
| `crawl <url>...` | Fetches pages with Crawlee and saves each as a markdown file, printing one line per page. `--out DIR` sets the folder (default `./pages`); `--browser` renders in Chromium; `--follow` also visits links on the same site; `--max-pages` caps the crawl (default 5, never more than 20). It respects `robots.txt`. |

`curl`, `jq` and `python3` are there for APIs and feeds. The sub-agent reads
the Members API, Wikipedia's plain-text extract and Google News RSS with
`curl`, then reads the three newest articles with `browse` (each call capped
at 28 s with `timeout`, so all three fit in one 90 s command); `crawl` is
there for it too. The prompt gives it the member's party and constituency
from the snapshot, and the Wikipedia article title stored there, so an MP who
shares a name with someone else (e.g. Paul Davies, MP for Colne Valley) gets
their own page; it uses the extract only if it is about this MP, and leaves
out news items plainly about someone else. If the
template has not been built, a job fails at once saying to run
`uv run sandbox_template.py`. To try one job without the chat:
`uv run researcher.py <member_id> "<member name>"`.

## Data and tests

```
uv run refresh_data.py   # rebuild data/house.json from the Members API and Wikidata
uv run pytest            # offline: no network, no keys
```

Each member in the snapshot has `id` (the Parliament member ID), `name`,
`party`, `constituency`, `gender`, `born` (from Wikidata), `member_since` and
`wikipedia`: their English Wikipedia article title from Wikidata, matched on
the Parliament member ID, or null. The snapshot is demo data, as old as its
snapshot date; the chat says so when asked how current it is.

Design and plan: `../docs/plans/2026-12-05-chat-jobs-*.md`.
