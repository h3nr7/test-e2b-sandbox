# Implementation Plan: GraphRAG over UK MPs

Design: [2026-12-06-graph-rag-design.md](./2026-12-06-graph-rag-design.md)
Linear: H3N-285 (tasks are its sub-issues H3N-286 to H3N-290)

## Overview

A fourth self-contained spike folder, `graph-rag/`. Seven stages, each one
command: fetch each MP's Wikipedia article, cut it into chunks, extract a
fixed set of connections with LangChain's `LLMGraphTransformer`, clean them
and load them into Memgraph with the 650 MPs from `house.json`, embed the
chunks for a plain-search baseline, chat with the graph through Cypher, and
run a list of questions through both systems side by side.

Task 1 lays the foundation. Tasks 2, 3 and 4 touch separate files and are
built in parallel, each in its own git worktree. Task 5 wires them together.

## Global constraints

- Everything lives in `graph-rag/`. Nothing is imported from the other
  spikes; copy what is needed.
- Python 3.12, `uv`. Dependencies: `langgraph`, `langchain-openai`,
  `langchain-experimental==0.4.2` (sunset upstream, so pinned),
  `langchain-memgraph`, `numpy`, `pydantic`, `python-dotenv`; `pytest` as a
  dev dependency. Only task 1 changes `pyproject.toml` and `uv.lock`.
- The graph is in Memgraph, reached only through
  `langchain_memgraph.MemgraphLangChain` and its `query(cypher, params)`.
  Do not use its `add_graph_documents()`.
- Keys come from the repo root's `.env` through `load_settings()`. Variables
  already in the environment win over `.env`. `.env` is never committed,
  copied or printed.
- Default model `gpt-5.4-mini`, overridable with `OPENAI_MODEL`. Embedding
  model `text-embedding-3-small`.
- Requests to Wikipedia carry the User-Agent
  `graph-rag-spike/0.1 (learning project)`. Contact details are added only
  from `WIKI_CONTACT`, never from anywhere else.
- Tests are offline: no network, no keys, no database. Run with
  `uv run pytest` from `graph-rag/`.
- Every stage is one command (`uv run stageN_name.py`), prints what it
  produced in a few lines, and stops with a one-line `[error] ...` and exit
  code 1 when something it needs is missing, naming what to run first.
- Everything in `graph-rag/data/` except `house.json` is generated and
  gitignored.
- Keep each module small and readable; this is a learning demo. Module
  docstrings say what the stage does and what it reads and writes.
- Commit with the Linear identifier in the message.

## Shared formats

Later tasks build against these exactly.

- `data/wiki/<member_id>.txt`: the article's plain text, nothing else.
- `data/chunks.jsonl`: one JSON object per line:
  `{"id": "39:0", "member_id": 39, "name": "John Whittingdale", "text": "..."}`.
  `id` is `"<member_id>:<n>"`, `n` from 0 within the member.
- `data/extracted/<member_id>.json`:
  ```json
  {"member_id": 163, "name": "Stephen Timms", "chunks": 3,
   "relationships": [
     {"source": "Stephen Timms", "type": "STUDIED_AT",
      "target": "Emmanuel College, Cambridge", "target_type": "Placeofstudy",
      "start_year": "1977", "end_year": "1978", "chunk": "163:0"}]}
  ```
  Raw transformer output: every relationship it returned, whatever its
  source or type. `start_year` and `end_year` are whatever strings came back,
  or null.
- `data/graph.json`:
  ```json
  {"edges": [{"mp": 163, "type": "STUDIED_AT", "label": "PlaceOfStudy",
              "target": "Emmanuel College, Cambridge",
              "start_year": "1977", "end_year": "1978", "source": "163:0"}],
   "stats": {"raw": 0, "kept": 0, "dropped_other_source": 0,
             "dropped_other_type": 0, "dropped_constituency_post": 0,
             "dropped_not_council": 0, "dropped_duplicate": 0,
             "merged_names": 0}}
  ```
- `data/index.npz`: numpy arrays `ids` (chunk ids, strings) and `vectors`
  (float32, one unit-length row per chunk, same order).
- Graph schema in Memgraph: as in the design's "The graph" section. Labels
  `MP`, `Party`, `Constituency`, `PlaceOfStudy`, `Employer`, `Council`,
  `Post`; relationships `MEMBER_OF`, `REPRESENTS`, `STUDIED_AT`, `WORKED_AT`,
  `COUNCILLOR_ON`, `HELD_POST`.

## Tasks

### 1. Foundation, fetch and chunk

**Linear:** H3N-286

**Goal:** `graph-rag/` exists as a `uv` project with the shared helpers, a
Memgraph compose file, and stages 1 and 2 working.

**Files affected:**
- `graph-rag/pyproject.toml`, `graph-rag/uv.lock` (new; project `graph-rag`)
- `graph-rag/docker-compose.yml` (new)
- `graph-rag/common.py` (new)
- `graph-rag/agent.py` (new; copied from `chat-jobs/agent.py`)
- `graph-rag/data/house.json` (new; copied from `chat-jobs/data/house.json`)
- `graph-rag/stage1_fetch.py`, `graph-rag/stage2_chunk.py` (new)
- `graph-rag/tests/test_common.py`, `test_fetch.py`, `test_chunk.py` (new)
- `.gitignore` (ignore `graph-rag/data/*` but not `graph-rag/data/house.json`)

**Interfaces (produces):**
- `common.py`:
  - `ROOT` (the `graph-rag/` folder), `DATA`, `WIKI_DIR`, `CHUNKS_FILE`,
    `EXTRACTED_DIR`, `GRAPH_FILE`, `INDEX_FILE`, `COMPARE_FILE`: `Path`s.
  - `DEFAULT_MODEL = "gpt-5.4-mini"`, `EMBED_MODEL = "text-embedding-3-small"`.
  - `class Settings(BaseModel)`: `openai_api_key` (hidden from repr),
    `openai_model`, `memgraph_url` (default `bolt://localhost:7687`, from
    `MEMGRAPH_URL`), `wiki_contact: str | None` (from `WIKI_CONTACT`).
  - `load_settings(need_openai: bool = True) -> Settings`: loads the repo
    root `.env` without overriding the environment; exits with
    `[error] missing in the environment or .env: OPENAI_API_KEY` when the key
    is needed and absent.
  - `class Member(BaseModel)`: `id`, `name`, `party`, `constituency`,
    `gender`, `born: str | None`, `member_since`, `wikipedia: str | None`.
  - `load_members(limit: int | None = None) -> list[Member]` in file order.
  - `read_chunks() -> list[dict]`; `fail(message) -> NoReturn` (prints
    `[error] message`, exits 1).
  - `connect_graph(settings) -> MemgraphLangChain`: connects, or `fail`s with
    "Memgraph is not reachable at <url>: run `docker compose up -d` in
    graph-rag/".
- `agent.py`: `build_loop(model, tools, system_prompt, *, checkpointer=None,
  on_tool=None)`, `truncate(text, limit=4000)`, as in chat-jobs, without the
  E2B parts and without `Stopped`.
- `stage1_fetch.py`: `fetch_article(title, user_agent) -> str | None`
  (None when the page is missing or has no text; raises on HTTP errors other
  than 429 after retries), `user_agent(contact) -> str`, `main()`.
- `stage2_chunk.py`: `chunk_text(text, size=4000) -> list[str]`, `main()`.

**What it does:**
- `docker-compose.yml`: service `memgraph` (image `memgraph/memgraph`, a
  pinned tag, Bolt on 7687, a named volume) and service `lab`
  (`memgraph/lab`, on http://localhost:3000, pointed at the `memgraph`
  service).
- Stage 1: standard library HTTP only. URL
  `https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&formatversion=2&titles=<title>`.
  One request at a time: 6.2 s apart without `WIKI_CONTACT`, 0.5 s with it.
  On 429 wait `Retry-After` seconds (10 if absent, at most 90), up to 6
  tries. Flags `--limit N`, `--force`. Skips members whose file exists.
  Prints a line every 25 articles and a last line with fetched, skipped and
  missing counts.
- Stage 2: reads every file in `data/wiki/`; cuts at line breaks; packs
  lines into chunks of at most 4,000 characters (a single longer line is its
  own chunk); drops everything from a line that is a heading `== References
  ==`, `== External links ==`, `== See also ==`, `== Notes ==` or `== Further
  reading ==` (any number of `=`); skips blank chunks. Rewrites
  `chunks.jsonl` whole each run. Prints articles, chunks and the average
  chunk length.

**Acceptance criteria:**
- [ ] `cd graph-rag && uv run pytest` passes offline.
- [ ] `uv run python -c "import common, agent, stage1_fetch, stage2_chunk"` exits 0.
- [ ] `docker compose config` in `graph-rag/` is valid and names both services.
- [ ] `uv run stage1_fetch.py --limit 3` writes three non-empty files in `data/wiki/` and a second run fetches nothing and says so.
- [ ] A 429 response in a test makes `fetch_article` wait and retry, and a page without text returns None.
- [ ] `uv run stage2_chunk.py` writes `data/chunks.jsonl`; every line parses, no chunk is over 4,000 characters unless it is a single line, and no chunk contains a References section.
- [ ] `uv run stage2_chunk.py` with no `data/wiki/` prints `[error]` naming stage 1 and exits 1.
- [ ] `git status` shows no file from `graph-rag/data/` other than `house.json`.

### 2. Extract with the graph transformer

**Linear:** H3N-287

**Goal:** stage 3 turns chunks into raw relationships with
`LLMGraphTransformer`, saved per MP.

**Files affected:**
- `graph-rag/stage3_extract.py` (new)
- `graph-rag/tests/test_extract.py` (new)

**Interfaces:**
- Consumes: `common` (settings, paths, `read_chunks`, `load_members`).
- Produces: `data/extracted/<member_id>.json` in the shared format;
  `build_transformer(model) -> LLMGraphTransformer`;
  `to_record(member_id, name, graph_documents, chunk_ids) -> dict`.

**What it does:**
- Transformer settings (amended after the first real run: the council node
  type is `LocalCouncil`, with an instruction that `COUNCILLOR_ON` is only
  for an elected seat on a local government council; originally `Council`):
  `allowed_nodes=["Person", "PlaceOfStudy", "Employer", "Council", "Post"]`; `allowed_relationships` as tuples
  `("Person", "STUDIED_AT", "PlaceOfStudy")`, `("Person", "WORKED_AT",
  "Employer")`, `("Person", "COUNCILLOR_ON", "Council")`, `("Person",
  "HELD_POST", "Post")`; `relationship_properties=["start_year",
  "end_year"]`; `additional_instructions` saying each text is part of a
  Wikipedia article about one UK MP named on its first line, to extract only
  relationships whose source is that MP using exactly that name, and that a
  constituency is not a post, a parliamentary committee is not a council, and
  being an MP or party member is not a job. Model temperature 0.
- Each chunk becomes a `Document` whose text is
  `Article subject: <name>\n\n<chunk text>`.
- Uses `aconvert_to_graph_documents`, at most 8 chunks in flight. A member's
  file is written only when all its chunks succeeded. Members that failed
  are listed at the end and the exit code is then 1.
- Flags `--limit N` (first N members in `house.json` order that have
  chunks), `--force`. Skips members whose file exists.
- Prints a line every 25 members and a last line with members done, skipped,
  failed, and relationships found.

**Acceptance criteria:**
- [ ] `uv run pytest` passes offline, with a test that `to_record` keeps every relationship with its source, type, target, target type, years and chunk id.
- [ ] `uv run stage3_extract.py --limit 5` (after stages 1 and 2 on at least 5 members) writes 5 files that match the shared format, and at least 4 of them contain a `STUDIED_AT` or `HELD_POST` relationship whose source is the MP's name.
- [ ] A second run with the same limit makes no model calls and says the 5 were skipped.
- [ ] With no `data/chunks.jsonl` it prints `[error]` naming stage 2 and exits 1.
- [ ] A test with a transformer stub that fails on one chunk shows that member's file is not written and the member is reported.

### 3. Clean the relationships and load Memgraph

**Linear:** H3N-288

**Goal:** stage 4 cleans the raw relationships into `graph.json` and loads
the whole graph into Memgraph.

**Files affected:**
- `graph-rag/stage4_graph.py` (new)
- `graph-rag/tests/test_graph.py` (new)

**Interfaces:**
- Consumes: `common`; `data/extracted/*.json` in the shared format.
- Produces: `data/graph.json` in the shared format; the Memgraph schema;
  `clean(records: list[dict], members: list[Member]) -> dict` (the
  `graph.json` content); `load(graph, members, edges) -> dict` (counts);
  `name_key(name) -> str`.

**What it does:**
- Amended after the first real run: `clean(records, members,
  chunk_texts=None)`; the constituency drop also covers `COUNCILLOR_ON`; a
  `COUNCILLOR_ON` is kept only if its target contains the word "council" or
  "borough" and is not the Privy Council (`dropped_not_council`); names are re-spelt from
  their source chunk before merging. See the design's cleaning rules.
- `clean` applies the design's cleaning rules in this order: other-source
  drop (names compared casefolded, with a leading Sir, Dame, Dr, Mr, Mrs, Ms
  or Lord removed), other-type drop, constituency-post drop, name merging,
  years (first run of four digits, else null), duplicate drop (same MP, type,
  target key and years).
- `name_key`: casefold, drop a leading "the ", remove punctuation, collapse
  spaces. Names with the same key become one node; the display name is the
  most frequent spelling. A dict `ALIASES` of at most 15 entries maps a key
  to a canonical display name (e.g. `"oxford university"` to `"University of
  Oxford"`).
- The label follows the type: `STUDIED_AT` to `PlaceOfStudy`, `WORKED_AT` to
  `Employer`, `COUNCILLOR_ON` to `Council`, `HELD_POST` to `Post`.
- `load`: `MATCH (n) DETACH DELETE n`; an index on `name` for each label and
  on `MP(id)`; one `UNWIND $rows` query for MPs with their party and
  constituency, then one per relationship type creating the edge with its
  properties. Labels and types in query text come only from the fixed lists.
- `main`: flags `--no-load` (write `graph.json` only). Prints the stats,
  then node counts per label and edge counts per type read back from
  Memgraph.

**Acceptance criteria:**
- [ ] `uv run pytest` passes offline, with one test per cleaning rule and one for `name_key`.
- [ ] With a hand-made `data/extracted/` of at least 3 members (in the shared format, including a relationship from another person, a constituency post and two spellings of one university), `uv run stage4_graph.py --no-load` writes a `graph.json` whose stats count each of those cases.
- [ ] With Memgraph running, `uv run stage4_graph.py` reports 650 `MP` nodes, 650 `MEMBER_OF` and 650 `REPRESENTS` edges, and the cleaned edges.
- [ ] Running it twice leaves the same counts (the load starts from empty).
- [ ] An edge read back from Memgraph carries `start_year`, `end_year` and `source`.
- [ ] With Memgraph stopped it prints the `[error]` line about `docker compose up -d` and exits 1; `--no-load` still works.
- [ ] With no `data/extracted/` it prints `[error]` naming stage 3 and exits 1.

**Risk:** Memgraph's Cypher differs from Neo4j's in places. If a load query
is refused, simplify the query rather than add a plugin image.

### 4. Plain search baseline

**Linear:** H3N-289

**Goal:** stage 5 builds the embedding index and `plain_rag.py` answers a
question from the most similar chunks.

**Files affected:**
- `graph-rag/stage5_index.py`, `graph-rag/plain_rag.py` (new)
- `graph-rag/tests/test_plain.py` (new)

**Interfaces:**
- Consumes: `common`; `data/chunks.jsonl`.
- Produces: `data/index.npz` in the shared format;
  `plain_rag.search(question_vector, ids, vectors, k=8) -> list[tuple[str, float]]`
  (pure numpy); `plain_rag.PlainRag(settings)` with
  `answer(question) -> tuple[str, list[dict]]` (the answer and the hits, each
  `{"id", "name", "score", "text"}`); `python plain_rag.py "<question>"`
  prints the hits' ids and names, then the answer.

**What it does:**
- Stage 5 embeds `"<name>\n\n<text>"` for each chunk with
  `langchain_openai.OpenAIEmbeddings`, 100 chunks per request, normalises
  each vector to unit length, saves `ids` and `vectors`. Rewrites the index
  whole each run. Prints chunks embedded and the vector size.
- `answer`: embeds the question, takes the top 8, makes one model call. The
  prompt gives the passages, each headed by its chunk id and MP name, and
  says to answer only from them and to say plainly when they do not hold the
  answer.

**Acceptance criteria:**
- [ ] `uv run pytest` passes offline, with a test that `search` returns the nearest made-up vectors in order with their scores.
- [ ] `uv run stage5_index.py` (after stage 2) writes `data/index.npz` with as many rows as there are chunks, each of length 1.
- [ ] `uv run plain_rag.py "Where did <an MP in the data> study?"` prints 8 hits and an answer that matches the article.
- [ ] A question the passages cannot answer gets a reply saying so, not a guess.
- [ ] With no index, `plain_rag.py` prints `[error]` naming stage 5 and exits 1; with no chunks, stage 5 names stage 2.

### 5. Graph chat, comparison and README

**Linear:** H3N-290

**Goal:** stage 6 chats with the graph, stage 7 compares both systems, and
the README explains every stage.

**Files affected:**
- `graph-rag/stage6_chat.py`, `graph-rag/stage7_compare.py` (new)
- `graph-rag/questions.txt` (new)
- `graph-rag/tests/test_chat.py` (new)
- `graph-rag/README.md` (new); root `README.md` (a fourth row and run line)

**Interfaces:**
- Consumes: `common`, `agent.build_loop`, `plain_rag.PlainRag`, the Memgraph
  schema from task 3.
- Produces: `stage6_chat.is_read_only(query) -> bool`;
  `stage6_chat.GraphChat(settings, echo=print)` with
  `ask(question, thread="chat") -> str`, which prints the `[tool]` lines
  through `echo` as the lookups happen; `main()`.

**What it does:**
- Tools: `find_nodes(text)` runs a `toLower(n.name) CONTAINS toLower($text)`
  query returning label, name and edge count, the 25 best-connected first;
  `run_cypher(query)` refuses anything `is_read_only` rejects (a query with
  the word CREATE, MERGE, SET, DELETE, DETACH, REMOVE, DROP, LOAD, CALL or
  FOREACH, any case), returns at most 50 rows with a note of how many more
  there were, and returns a database error as text.
- Each tool call prints `[tool] <name>: <argument>` and then
  `       -> N rows` (or `-> refused`, `-> error: <first line>`).
- System prompt: the schema as in the design (labels, relationships,
  properties and what each means), Memgraph notes (`-[*BFS ..4]-` for a path,
  no `shortestPath()`, `toLower(x) CONTAINS`), and the rules: look names up
  with `find_nodes` first; answer only from query results, never from memory;
  use `count()` for totals; name the facts used; say when the graph has
  nothing; for "what links A and B" prefer a link other than a shared party.
- Chat: plain `input()` loop with prompt `> `; piped stdin works, echoing
  each line as `> line`; conversation memory with one thread; at most 8 model
  turns per message, with a clear reply when the cap is hit; `/plain
  <question>` prints the plain-search answer with its hits; `/quit` or end of
  input exits 0.
- Stage 7: reads `questions.txt` (one question per line; blank lines and
  `#` lines ignored), runs each through `GraphChat.ask` with a fresh thread
  and through `PlainRag.answer`, prints both, and writes `data/compare.md`
  with, per question: the question, the graph's `[tool]` lines, the graph
  answer, the plain hits (id and name), the plain answer.
- `questions.txt`: 8 questions covering the design's six kinds, with real
  names chosen from the loaded graph.
- README: what GraphRAG is in a paragraph; the pipeline diagram; one section
  per stage (what it does, the command, what to open afterwards, what it
  costs in time and model calls); the graph schema; five example Cypher
  queries to try in Memgraph Lab; what the comparison showed; what was
  deliberately left out; the note that `langchain-experimental` is sunset and
  that stage 4 empties the database.

**Acceptance criteria:**
- [ ] `uv run pytest` passes offline, with tests that `is_read_only` accepts a `MATCH ... RETURN` and rejects each write word in any case.
- [ ] With the graph loaded, piping "which MPs studied at <a place in the graph>?" into `uv run stage6_chat.py` prints a `find_nodes` line, a `run_cypher` line with the Cypher and row count, and an answer whose names match a direct Cypher query.
- [ ] A follow-up question in the same session that relies on the previous one ("and which of them are Labour?") is answered from a new query.
- [ ] Asking the chat to delete something leaves the node counts unchanged.
- [ ] A question about something not in the graph gets a reply saying the graph does not hold it.
- [ ] `/plain <question>` prints hits and an answer; `/quit` exits 0.
- [ ] `uv run stage7_compare.py` writes `data/compare.md` with all 8 questions, each with both answers.
- [ ] With Memgraph stopped, stages 6 and 7 print the `[error]` line and exit 1.
- [ ] The README's commands, run in order on a fresh checkout with `--limit 20` on stages 1 and 3, work as written.

**Depends on:** tasks 3 and 4.
