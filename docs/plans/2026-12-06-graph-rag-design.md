# GraphRAG over UK MPs: design

Date: 2026-12-06
Status: approved
Size: feature
Linear: H3N-285
Project: Learnings
Builds on: [2026-12-05-chat-jobs-design.md](./2026-12-05-chat-jobs-design.md) (reuses its `house.json` snapshot and its chat loop pattern)

## Intent

A fourth learning spike. The earlier spikes were about agents and sandboxes;
this one is about retrieval. It builds a small GraphRAG: a knowledge graph of
UK MPs made from structured data and from Wikipedia text, and a terminal chat
that answers connection questions by querying that graph.

The point is to understand how text becomes a graph and what a graph can
answer that ordinary text search cannot. So every step is a separate stage
that can be run on its own and leaves output that can be opened and read, and
a plain text-search RAG is built alongside for comparison.

## Goals, non-goals, anti-goals

**Goals**

- Answer connection questions, e.g. "which MPs studied at the London School
  of Economics?", "which Labour MPs were councillors and later held a Treasury
  post?", "what links MP A and MP B?".
- Seven stages, each one command, each printing what it produced.
- A chat that shows every graph lookup before the answer.
- A side-by-side run of the same questions through the graph chat and
  through plain text search.

**Non-goals**

- Big-picture questions and Microsoft-style GraphRAG (community detection and
  community summaries).
- Open-ended extraction: the graph holds a fixed set of connections only.
- The crawled news and research files in `chat-jobs/outputs/`.
- A vector database, a web UI, automated scoring of answers, incremental
  updates, production hardening.

**Anti-goals** (it fails if any of these is true, even if it runs)

- The stages are hidden inside a library call, so nothing can be inspected
  between them.
- The chat answers from the model's own memory of UK politics instead of
  from the graph.
- It takes more than a short README to run.

## Constraints

- A new self-contained folder, `graph-rag/`, beside the other spikes. It
  imports nothing from them; what it needs is copied in.
- Python 3.12, `uv`, pydantic, LangGraph, OpenAI models, keys from the repo
  root `.env`. Terminal only.
- Keep it simple: this is for learning.
- Wikipedia's API allows 10 requests a minute to a client that gives no
  contact details and 200 a minute to one that does (measured and read from
  the Wikimedia rate-limit page on 2026-12-06). The user's contact details are
  never put in a request unless they set them themselves.
- `langchain-experimental`, the home of `LLMGraphTransformer`, was sunset in
  May 2026 and its repository is archived. Version 0.4.2 still installs and
  works with the current LangChain core and `gpt-5.4-mini` (probed). It is
  pinned.

## Approaches

Three were put to the user.

| | A. Hand-built, files only | B. Same stages, graph database | C. Off-the-shelf library |
|---|---|---|---|
| Graph lives in | NetworkX, a JSON file | Neo4j or Memgraph in Docker | inside the library |
| Stages visible | yes | yes | no |
| Queries | three fixed tools | Cypher written by the agent | the library's own |
| Cost | hand-written name merging, no drawn graph | a service to run; the model can write wrong Cypher | hidden stages, ignores the fixed set, many model calls |

The user's answers moved the choice from A to a mix:

- "can you use langchain graph transformer but still have the stages?" Yes:
  the extraction stage uses `LLMGraphTransformer`, limited to the fixed set.
- "can langchain provide the graph db?" LangChain ships no graph database,
  only connectors to them (and a thin in-memory wrapper around NetworkX).
- "I want to use something like memgraph, otherwise neo4j." So the graph
  lives in **Memgraph**, reached through LangChain's `langchain-memgraph`
  connector.

**Picked: B, with Memgraph, and LangChain's graph transformer for
extraction.** Everything else stays hand-built in stages.

## The design

### How it fits together

```
house.json ──────────────────────────────────────────────┐
                                                         ▼
Wikipedia ─1 fetch→ wiki/*.txt ─2 chunk→ chunks.jsonl ─3 extract→ extracted/*.json ─4 graph→ graph.json → Memgraph
                                             │                                                              │
                                             └─5 index→ index.npz ──→ plain search ─┐                       │
                                                                                    ▼                       ▼
                                                                      7 compare ◄── answers ◄── 6 chat (Cypher)
```

Stages 1 to 4 build the graph. Stage 5 builds the plain-search index from
the same chunks. Stage 6 is the chat. Stage 7 runs a list of questions through
both and writes them side by side.

### Files

```
graph-rag/
  pyproject.toml, uv.lock
  docker-compose.yml     Memgraph and Memgraph Lab
  common.py              settings, paths, members, small file helpers
  agent.py               the tool-calling loop (copied from chat-jobs)
  stage1_fetch.py        Wikipedia article text      -> data/wiki/<member_id>.txt
  stage2_chunk.py        articles split into chunks  -> data/chunks.jsonl
  stage3_extract.py      LLMGraphTransformer         -> data/extracted/<member_id>.json
  stage4_graph.py        clean, merge, load          -> data/graph.json, Memgraph
  stage5_index.py        embed the chunks            -> data/index.npz
  plain_rag.py           plain search and answer
  stage6_chat.py         the graph chat
  stage7_compare.py      both systems on questions   -> data/compare.md
  questions.txt          the test questions
  data/house.json        copied from chat-jobs (committed)
  tests/
  README.md
```

Everything in `data/` except `house.json` is generated and gitignored.

### The graph

Node labels and where they come from:

| Label | Key | From |
|---|---|---|
| `MP` | `id` (Parliament member ID), plus `name`, `gender`, `born`, `member_since` | `house.json`, all 650 |
| `Party` | `name` | `house.json` |
| `Constituency` | `name` | `house.json` |
| `PlaceOfStudy` | `name` | Wikipedia, extracted |
| `Employer` | `name` | Wikipedia, extracted |
| `Council` | `name` | Wikipedia, extracted |
| `Post` | `name` | Wikipedia, extracted |

Relationships, all starting at an `MP`:

| Relationship | To | Properties |
|---|---|---|
| `MEMBER_OF` | `Party` | none |
| `REPRESENTS` | `Constituency` | none |
| `STUDIED_AT` | `PlaceOfStudy` | `start_year`, `end_year`, `source` |
| `WORKED_AT` | `Employer` | `start_year`, `end_year`, `source` |
| `COUNCILLOR_ON` | `Council` | `start_year`, `end_year`, `source` |
| `HELD_POST` | `Post` | `start_year`, `end_year`, `source` |

`source` is the chunk the fact came from (`"<member_id>:<chunk number>"`), so
any edge can be traced back to its text. Years are four-digit strings or
absent.

### The stages

Stages 1 to 3 take `--limit N` (the first N members in `house.json`) so a
small run is possible, and skip work whose output already exists; `--force`
redoes it. Later stages use whatever the earlier ones produced.

1. **Fetch.** One request per MP to Wikipedia's extracts API (plain text,
   following redirects), using the `wikipedia` title in `house.json`. It
   paces itself to Wikipedia's limit and waits as told on HTTP 429. If
   `WIKI_CONTACT` is set (in `.env` or the environment) it is added to the
   User-Agent and the faster rate is used. A page with no text is reported
   and skipped; a re-run tries it again.
2. **Chunk.** Each article is cut at paragraph breaks into chunks of up to
   4,000 characters. Everything from a "References", "External links", "See
   also", "Notes" or "Further reading" heading on is dropped. Output is one
   JSON line per chunk with its id, member and text.
3. **Extract.** Each chunk goes through `LLMGraphTransformer` with the four
   allowed relationships and the two year properties. The chunk is prefixed
   with the MP's name, and the transformer is told to extract only
   relationships that start at that MP. Several chunks run at once. The raw
   result is saved per MP, unfiltered, so the next stage's cleaning is
   visible.
4. **Graph.** Cleans the raw relationships (rules below), writes
   `graph.json`, then empties Memgraph and loads the 650 MPs, their parties
   and constituencies, and the cleaned relationships. Prints counts per label
   and per relationship. `--no-load` stops after `graph.json`.
5. **Index.** Embeds every chunk with `text-embedding-3-small` and saves the
   vectors with numpy. No vector database.
6. **Chat.** See below.
7. **Compare.** See below.

**Cleaning rules in stage 4**, each counted and printed:

- Keep a relationship only if its source is the article's MP (names compared
  without case and without titles such as Sir, Dame, Dr).
- Keep only the four relationship types; the target's label follows from the
  type, whatever the transformer called it.
- Drop a `HELD_POST` or `COUNCILLOR_ON` whose target is a constituency name
  or "MP for ..." (the transformer sometimes reads "MP for East Ham" as a
  post or a council seat).
- Keep a `COUNCILLOR_ON` only if the target's name contains the word
  "council" or "borough" and is not the Privy Council. Real output used this relationship
  for any body an MP belonged to (all-party groups, the Shadow Cabinet).
- Restore each name's spelling from its source chunk: the transformer
  title-cases names ("Bbc Radio London", "University Of Edinburgh"), so the
  name is looked up in the chunk it came from, ignoring case, and the text's
  own spelling is used.
- Merge names that differ only by case, punctuation, spacing or a leading
  "The", and apply a short hand-written alias table (e.g. "Oxford University"
  to "University of Oxford").
- Reduce years to four digits; drop exact duplicates.

Merging is deliberately simple. Colleges stay separate from their
universities; the chat finds them by searching names.

### The chat (stage 6)

A LangGraph tool-calling loop with conversation memory, at most 8 model turns
per message, with two tools:

- `find_nodes(text)`: nodes whose name contains the text, with their label
  and how many edges they have. Used to turn what the user typed into the
  exact names in the graph.
- `run_cypher(query)`: runs one read-only Cypher query and returns the rows.
  A query containing a write clause is refused. A database error comes back
  as text, so the agent can correct its query.

The system prompt holds the graph's schema, a few notes on Memgraph's Cypher
(for paths it uses `-[*BFS ..4]-`; there is no `shortestPath()`), and the
rules: look names up first, answer only from query results, say which facts
were used, and say so when the graph has nothing.

What the user sees:

```
> which MPs studied at the LSE?
[tool] find_nodes: london school of economics
       -> 3 nodes
[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy) WHERE p.name = 'London School Of Economics' RETURN m.name ORDER BY m.name
       -> 31 rows
[chat] 31 MPs studied at the London School of Economics: ...
```

Commands: `/plain <question>` answers the same question with plain search,
for a quick comparison; `/quit` ends. Piped input works, one message per line.

### Plain search (the baseline)

`plain_rag.py` embeds the question, takes the 8 most similar chunks by cosine
similarity, and makes one model call that must answer only from those
passages. It prints which chunks it used.

### Compare (stage 7)

Reads `questions.txt`, runs each question through the graph chat (a fresh
conversation each) and through plain search, prints both, and writes
`data/compare.md` with, per question: the graph lookups, the graph answer,
the chunks plain search used, and the plain answer. A person reads it; nothing
is scored automatically.

The questions cover: listing everyone with one connection, counting,
two-connection questions, a path between two MPs, a single-MP fact (both
should manage), and a free-text question the graph cannot answer (plain search
should win). The comparison is meant to show both directions.

### Errors and edge cases

- Memgraph not running: stages 4, 6 and 7 stop with one line saying to run
  `docker compose up -d`.
- A missing earlier stage: each stage stops with one line naming the stage
  to run first.
- Extraction fails for a chunk (rate limit, bad response): that MP's file is
  not written, the MP is listed at the end, and a re-run retries only those.
- Wikipedia has no page or no text: reported, skipped, and that MP simply
  has no extracted connections.
- The agent writes invalid Cypher: the error text goes back to it.
- A query returns many rows: 50 are shown to the model with a count of the
  rest; the prompt tells it to use `count()` for totals.
- Stage 4 empties whatever database `MEMGRAPH_URL` points at. The README
  says so.

### Testing

Offline unit tests, no network, keys or database: chunking, the cleaning
rules, the read-only check, plain search over made-up vectors, the Wikipedia
response handling and the conversion of transformer output. The pipeline is
then run for real on all 650 MPs and the comparison read by hand.

### Not doing

Community summaries, a vector database, Neo4j, entity resolution beyond the
simple rules, scoring, a UI, the crawled news files.

## Decisions

**Made by the user**

- Data: `house.json` for all 650 MPs plus each MP's Wikipedia article; not
  the crawled files.
- Question type: connection questions.
- Delivery: "you build it all, explain after but split into the stages that
  can be run one at a time."
- Connections: the fixed small set (party, constituency, education, earlier
  jobs, councils, posts).
- Asking: a terminal chat that shows its lookups.
- Proof: graph and plain search side by side on test questions.
- Extraction with LangChain's graph transformer, keeping the stages.
- Graph database: Memgraph, otherwise Neo4j.
- "then just design, plan and built it", and "use linear".

**Calls made by Claude** (the user asked for no further questions)

- Memgraph over Neo4j, as the user's first choice; it probed fine (v3.14).
- The graph is loaded with plain Cypher through the connector's `query()`,
  not the connector's `add_graph_documents()`. That method drops relationship
  properties (the years and the source chunk) and matches nodes by id across
  labels, which would join a post and a constituency of the same name.
- The chat's graph tool is "write Cypher", not three fixed lookup tools: with
  a graph database, Cypher is the thing to learn, and the printed query shows
  exactly how the graph was walked. `find_nodes` is kept for name lookup.
- Extraction works per chunk, not per article, with the MP's name prefixed.
- Seven stages; chunking is its own stage because both systems use the same
  chunks.
- Full articles, not just the introduction: education and early career are
  below the introduction.
- Plain search uses numpy, not a vector database.
- `/plain` in the chat.
- Fetching defaults to Wikipedia's slow rate; `WIKI_CONTACT` speeds it up.
- No builder-check review of this document: the user asked to go straight to
  building.
- Amended after the first real run on 116 MPs (2026-12-06): the council node
  type given to the transformer is `LocalCouncil` with a stricter
  instruction, which cut wrong council seats from 43 to 7 on a 15-MP probe;
  stage 4 gained the "must be a council" rule and the spelling restore above.
  The graph label stays `Council`.

## How we know it works

- Each stage runs as one command and prints what it produced.
- After a full run the graph holds 650 MPs and extracted connections for the
  MPs whose pages had text.
- In the chat, a connection question produces `[tool]` lines with the Cypher
  and a correct answer, checked against the Wikipedia text for a sample.
- `data/compare.md` shows at least one question the graph answers and plain
  search does not, and at least one the other way round.
- `uv run pytest` passes offline.

## Left to the builder

- The exact wording of the prompts and of the transformer's extra
  instructions.
- The alias table's entries, kept short.
- The final wording of the questions in `questions.txt`, chosen once the
  graph exists.
- The pinned Memgraph image tag.
