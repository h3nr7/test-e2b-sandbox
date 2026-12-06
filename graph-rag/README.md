# graph-rag

The fourth spike ([H3N-285](https://linear.app/h3nr7/issue/H3N-285)). It builds a small
GraphRAG over the 650 UK MPs: a knowledge graph made from Parliament's data and the MPs'
Wikipedia articles, and a terminal chat that answers questions by querying that graph. A plain
text-search RAG is built alongside, so the two can be compared on the same questions.

Each step is its own stage and leaves a file you can open, so you can see how text turns into a
graph. It is a learning demo, not something to keep. It shares no code with the other spikes.

## GraphRAG in a paragraph

Plain RAG (retrieval-augmented generation) cuts documents into chunks, turns each chunk into an
embedding (a list of numbers that captures its meaning), and for each question finds the few
chunks whose embeddings are closest to the question's. A model then answers from those chunks.
That works well when the answer sits in one or two passages. It fails when the answer is spread
across many documents ("which MPs studied at the LSE?" needs every MP's article) or needs counting
or joining facts. GraphRAG reads the documents once, ahead of time, and pulls out facts as
nodes and edges (`Rachel Reeves -STUDIED_AT-> London School of Economics`). Those go into a graph
database. At question time the model writes a query against the graph instead of reading
passages. So it can list, count and follow links across all the documents at once. The price is
an extraction step that can be wrong, and a graph that only holds the kinds of facts you chose to
extract.

## The pipeline

```mermaid
flowchart LR
    house[("data/house.json<br/>650 MPs, committed")]
    wikipedia(["Wikipedia API"])

    wiki[("data/wiki/<br/>member_id.txt")]
    chunks[("data/chunks.jsonl")]
    extracted[("data/extracted/<br/>member_id.json")]
    graphjson[("data/graph.json")]
    memgraph[("Memgraph<br/>the graph")]
    index[("data/index.npz")]
    compare[("data/compare.md")]

    wikipedia -->|"1 fetch"| wiki
    house --> wiki
    wiki -->|"2 chunk"| chunks
    chunks -->|"3 extract<br/>LLMGraphTransformer"| extracted
    extracted -->|"4 clean"| graphjson
    graphjson -->|"4 load"| memgraph
    house -->|"4 load: MPs, parties, seats"| memgraph
    chunks -->|"5 embed"| index

    subgraph answer["Two ways of answering"]
        chat["6 graph chat<br/>writes Cypher"]
        plain["plain search<br/>8 nearest chunks"]
    end

    memgraph --> chat
    index --> plain
    chunks --> plain
    chat -->|"7 compare"| compare
    plain -->|"7 compare"| compare
```

Stages 1 to 4 build the graph. Stage 5 builds the plain-search index from the same chunks.
Stage 6 is the chat. Stage 7 asks both systems the same questions and writes the answers side by
side.

## Setup

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Docker.

1. Keys go in the repo root's `.env` (one level above this folder), shared with the other spikes.
   This spike needs only `OPENAI_API_KEY`. Optional: `OPENAI_MODEL` (default `gpt-5.4-mini`),
   `MEMGRAPH_URL` (default `bolt://localhost:7687`), and `WIKI_CONTACT`, an email or URL that
   stage 1 adds to its User-Agent so Wikipedia allows faster fetching. Nothing is sent to
   Wikipedia about you unless you set `WIKI_CONTACT` yourself.
2. Start Memgraph and Memgraph Lab:

   ```
   cd graph-rag
   docker compose up -d
   ```

   Memgraph listens on `bolt://localhost:7687`. Lab, a browser UI where you can type Cypher and
   see the graph drawn, is at http://localhost:3000; it is set up to connect to the Memgraph
   container. `docker compose down` stops both; the data stays in a Docker volume.

Every command below runs from `graph-rag/`. Each stage prints what it made. If something it needs
is missing, it stops with one `[error]` line that names the stage to run first.

## The stages

To try it small, use `--limit 20` on stages 1 and 3. Every later stage uses whatever the earlier
ones produced.

### Stage 1: fetch

```
uv run stage1_fetch.py --limit 20
```

**What it does.** For each MP in `data/house.json`, it asks Wikipedia's API for the article as
plain text and saves it as `data/wiki/<member_id>.txt`. It skips MPs whose file already exists,
so you can stop it and run it again. `--force` fetches again; after that, run stage 3 with
`--force` too, because its saved files point at the old chunks.

**Why.** The graph needs text to extract facts from. `house.json` only has each MP's party,
constituency, gender and dates; the articles have their education, jobs, council seats and posts.

**Look at.** `data/wiki/39.txt` (John Whittingdale, the first MP in `house.json`).

**Cost.** No model calls. Wikipedia allows about 10 requests a minute from a client that gives
no contact details, so the stage waits 6.2 s between requests: about 10 pages a minute, a bit
over an hour for all 650. With `WIKI_CONTACT` set it waits 0.5 s instead. When Wikipedia
answers HTTP 429 (too many requests), it waits as told and tries again.

### Stage 2: chunk

```
uv run stage2_chunk.py
```

**What it does.** Cuts each article at line breaks into chunks of at most 4,000 characters. It
drops everything from a "References", "External links", "See also", "Notes" or "Further reading"
heading onwards. It writes `data/chunks.jsonl`, one JSON object per chunk:
`{"id": "39:0", "member_id": 39, "name": "John Whittingdale", "text": "..."}`. The id is
`<member_id>:<chunk number>`.

**Why.** A model reads a chunk better than a whole article, and plain search needs passages of a
size it can compare. Both systems use these same chunks, so the comparison is fair. Every graph
edge later records the id of the chunk it came from.

**Look at.** `head -c 1500 data/chunks.jsonl`.

**Cost.** Under a second. All 650 articles made 1,386 chunks, about 2,900 characters each.

### Stage 3: extract

```
uv run stage3_extract.py --limit 20
```

**What it does.** Sends each chunk to LangChain's `LLMGraphTransformer`. The transformer asks the
model to return nodes and relationships, limited here to four kinds: `STUDIED_AT` a place of
study, `WORKED_AT` an employer, `COUNCILLOR_ON` a local council, and `HELD_POST` a post. Each
can carry a `start_year` and `end_year`. The chunk is prefixed with `Article subject: <MP name>`,
and the instructions say to extract only facts about that MP. The result is saved, unfiltered, as
`data/extracted/<member_id>.json`. Up to 8 chunks are sent at once. An MP's file is written only
when all their chunks succeeded; a re-run retries only the missing ones.

**Why.** This is the step that turns text into a graph. The output is saved raw on purpose, so
you can see what the model got wrong before stage 4 cleans it.

**Look at.** `data/extracted/163.json` (Stephen Timms). Look at the `target` spellings and
`target_type`. In other MPs' files, look for relationships whose `source` is someone else, or
whose target is a constituency: stage 4 removes those.

**Cost.** One model call per chunk. A run on 116 MPs took about 96 seconds; three MPs take
about 4 seconds. All 650 are 1,386 calls: five to ten minutes.

### Stage 4: clean and load the graph

```
uv run stage4_graph.py
```

**What it does.** Cleans the extracted relationships (see "What cleaning removes" below) and
writes them to `data/graph.json` with a count for each rule. Then it **empties the Memgraph
database** and loads all 650 MPs with their party and constituency from `house.json`, and the
cleaned edges. `--no-load` stops after `graph.json`.

**Why.** The model's output is messy: wrong subjects, constituencies read as posts, the same
university spelt three ways. Cleaning it in code you can read keeps the graph honest.
The load uses plain Cypher, not the connector's `add_graph_documents()`, because that drops the
years and the source chunk.

**Look at.** The printed counts. `data/graph.json`: its `stats` say how much each rule removed.
Then open Lab and run the queries in "Try it in Memgraph Lab". To trace a fact back to its text,
read an edge's `source` (say `163:0`) and run `grep '"id": "163:0"' data/chunks.jsonl`.

**Cost.** No model calls. A few seconds.

### Stage 5: index for plain search

```
uv run stage5_index.py
```

**What it does.** Embeds each chunk (`"<MP name>\n\n<chunk text>"`) with
`text-embedding-3-small`, 100 chunks per request, scales each vector to length 1, and saves the
chunk ids and vectors in `data/index.npz`. You can then try plain search on its own:

```
uv run plain_rag.py "Where did John Whittingdale study?"
```

That embeds the question, takes the 8 chunks with the highest cosine similarity (a numpy dot
product; no vector database), and makes one model call that may answer only from those passages.

**Why.** It is the baseline: ordinary RAG over the same chunks, so you can see what the graph
adds and what it loses.

**Look at.** The 8 hits `plain_rag.py` prints, with their scores, before the answer.

**Cost.** One embedding request per 100 chunks: 855 chunks took about 5 seconds. Each
`plain_rag.py` question is one embedding and one model call.

### Stage 6: chat with the graph

```
uv run stage6_chat.py
```

**What it does.** A terminal chat. Each message goes to a LangGraph tool-calling loop (at most 8
model turns per message) that has two tools:

- `find_nodes(text)` finds nodes whose name contains the text, best connected first. The model
  uses it to learn the exact names in the graph ("LSE" is stored as "London School of
  Economics").
- `run_cypher(query)` runs one read-only Cypher query and returns up to 50 rows. A query is
  refused unless it starts with MATCH, OPTIONAL MATCH, WITH, UNWIND, RETURN or SHOW; it is also
  refused if it holds a hexadecimal number or one of these words in any case, even right after a
  number (`0SET`), but not inside a longer word (`offset`): CREATE, MERGE, SET, DELETE, DETACH,
  REMOVE, DROP, LOAD, CALL, FOREACH, and Memgraph's ALTER, GRANT, REVOKE, DENY, TERMINATE,
  STORAGE, RECOVER, FREE, ANALYZE, LOCK, UNLOCK, REGISTER. A word filter is a first line of
  defence for a demo, not a security boundary; if anything ever gets through, stage 4 rebuilds
  the graph. A database error goes back to the model as text, so it can fix its query.

The system prompt holds the schema, some notes on Memgraph's Cypher, and the rules: look names
up first, answer only from query results, never from memory, and say so when the graph has
nothing. Every lookup is printed before the answer. The chat remembers the conversation, so
follow-up questions work. `/plain <question>` answers with plain search instead, and `/quit`
ends. Piped input works too, one message per line.

A real session (from an earlier run with 269 articles loaded; with all 650 the first answer has
30 names):

```
$ printf '%s\n' "which MPs studied at the London School of Economics?" "and which of them are Labour?" "/quit" | uv run stage6_chat.py
[chat] graph: 650 MPs, 3200 extracted facts. Commands: /plain <question>, /quit
> which MPs studied at the London School of Economics?
[tool] find_nodes: London School of Economics
       -> 1 node
[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy {name:'London School of Economics'}) RETURN DISTINCT m.name AS mp ORDER BY mp
       -> 12 rows
[chat] The graph shows these MPs studied at **London School of Economics**:
- Anneliese Dodds
- Dan Carden
...
- Yvette Cooper

Fact used: `STUDIED_AT London School of Economics`.
> and which of them are Labour?
[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy {name:'London School of Economics'})-[:<--?]-(x) RETURN 1
       -> error: {neo4j_code: Memgraph.ClientError.MemgraphError.MemgraphError} {message: Invalid query. ...
[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(:PlaceOfStudy {name:'London School of Economics'}), (m)-[:MEMBER_OF]->(party:Party {name:'Labour'}) RETURN DISTINCT m.name AS mp ORDER BY mp
       -> 7 rows
[chat] Of the MPs who studied at the London School of Economics, these are Labour:
- Dan Carden
...
```

The second question shows two things: the model wrote a broken query, read the error and fixed
it; and it answered from a new query, using the first question as context.

**Look at.** The `[tool]` lines. The Cypher is the whole story of how the graph was walked; copy
it into Lab to see the same result drawn.

**Cost.** Two to eight model calls per message, usually three (`find_nodes`, `run_cypher`, the
answer). A few seconds each.

### Stage 7: compare

```
uv run stage7_compare.py
```

**What it does.** Reads `questions.txt` (one question per line; blank lines and `#` lines are
skipped). Each question goes through the graph chat, with a fresh conversation each, and through
plain search. It prints both and writes `data/compare.md`: for each question, the graph's
lookups, the graph's answer, the chunks plain search used and the plain answer. Nothing is
scored; you read it.

**Why.** To see, on the same questions, where a graph helps and where it does not.

**Look at.** `data/compare.md`.

**Cost.** 8 questions took about 30 seconds: per question one embedding and one model call for
plain search, and two to eight model calls for the graph.

## The graph

| Label | Properties | From |
|---|---|---|
| `MP` | `id` (Parliament member ID), `name`, `gender`, `born`, `member_since` (dates as `"YYYY-MM-DD"` strings) | `house.json`, all 650 |
| `Party` | `name` | `house.json` |
| `Constituency` | `name` | `house.json` |
| `PlaceOfStudy` | `name` | Wikipedia, extracted |
| `Employer` | `name` | Wikipedia, extracted |
| `Council` | `name` | Wikipedia, extracted |
| `Post` | `name` | Wikipedia, extracted |

| Relationship | Properties |
|---|---|
| `(MP)-[:MEMBER_OF]->(Party)` | none |
| `(MP)-[:REPRESENTS]->(Constituency)` | none |
| `(MP)-[:STUDIED_AT]->(PlaceOfStudy)` | `source`, `start_year`, `end_year` |
| `(MP)-[:WORKED_AT]->(Employer)` | `source`, `start_year`, `end_year` |
| `(MP)-[:COUNCILLOR_ON]->(Council)` | `source`, `start_year`, `end_year` |
| `(MP)-[:HELD_POST]->(Post)` | `source`, `start_year`, `end_year` |

`source` is the chunk the fact came from (`"<member_id>:<n>"`). Years are four-digit strings, and
absent when the text did not give them. Every MP has a party and a constituency; only MPs whose
article went through stage 3 have the other four kinds of edge. Colleges are separate nodes from
their universities ("Balliol College, Oxford" and "University of Oxford"), and one council can
appear under two names ("Leeds City Council" and "City of Leeds Council"). That is why the chat
searches names with `find_nodes` before it queries.

## Try it in Memgraph Lab

Open http://localhost:3000, connect, and paste these into the query box. Queries that return
nodes and edges are drawn as a graph. Memgraph's Cypher has no `shortestPath()`; a path is
`-[*BFS ..4]-`, and the part in brackets after it can filter which edges the path may use.

One MP and everything they connect to (drawn as a graph):

```cypher
MATCH (m:MP {name: 'Stephen Timms'})-[r]->(x) RETURN m, r, x
```

The ten most common places of study:

```cypher
MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy)
RETURN p.name AS place, count(DISTINCT m) AS mps ORDER BY mps DESC LIMIT 10
```

Who studied at the LSE, by party:

```cypher
MATCH (m:MP)-[:STUDIED_AT]->(:PlaceOfStudy {name: 'London School of Economics'})
MATCH (m)-[:MEMBER_OF]->(party:Party)
RETURN party.name AS party, collect(DISTINCT m.name) AS mps ORDER BY party
```

The shortest link between two MPs that is not their party (return `p` instead to see it drawn):

```cypher
MATCH p = (a:MP {name: 'John McDonnell'})-[*BFS ..4 (r, n | type(r) <> 'MEMBER_OF')]-(b:MP {name: 'Ed Davey'})
RETURN [x IN nodes(p) | x.name] AS names, [r IN relationships(p) | type(r)] AS links
```

Councillors who later held a Treasury post (years are strings, so `toInteger` them to compare):

```cypher
MATCH (m:MP)-[c:COUNCILLOR_ON]->(council:Council), (m)-[h:HELD_POST]->(post:Post)
WHERE post.name CONTAINS 'Treasury' AND toInteger(h.start_year) > toInteger(c.end_year)
RETURN DISTINCT m.name AS mp, council.name AS council, c.end_year AS left_council,
       post.name AS post, h.start_year AS from
ORDER BY mp, from
```

## What cleaning removes, and why

`LLMGraphTransformer` does what it is asked only roughly. Stage 4 fixes what it can, in this
order, and counts each fix in `data/graph.json`. On all 650 articles: 5,883 raw relationships,
5,354 kept.

| Rule | Removed or changed (650 articles) | Why |
|---|---|---|
| The source must be the article's MP (ignoring case and titles such as Sir, Dame, Dr) | 17 | The model sometimes records facts about a spouse, a predecessor or a rival. |
| Only the four relationship types | 0 | `strict_mode` already enforces this; the rule is a safety net. The node's label always follows from the type, whatever the model called it. |
| No constituency as a post or council | 275 | The model reads "MP for East Ham" as a post, or as a council seat. |
| A council must be named as one ("council" or "borough", not the Privy Council) | 137 | The model uses "councillor on" for any body an MP belonged to: all-party groups, the Shadow Cabinet, select committees. |
| Restore the text's own spelling | (not counted) | The model title-cases names: "Bbc Radio London", "University Of Edinburgh". Each name is looked up as a whole name, ignoring case, in the chunk it came from (a capitalised match first), and the text's spelling is used. |
| Merge names that differ only by case, punctuation, spacing or a leading "The", plus a short alias table ("Oxford University" becomes "University of Oxford") | 82 spellings merged | So one university is one node. |
| Years cut to four digits; exact duplicates dropped | 100 duplicates | "June 2010" becomes "2010"; one fact found in two chunks becomes one edge. |

What it cannot fix: facts the model got wrong but that look right. For example, Mary Creagh's
article says she was "the PPS to the Chief Secretary to the Treasury"; the graph says she *held*
the post of Chief Secretary to the Treasury. Some posts are still former constituencies
("Manchester Gorton"), and a misspelt name cannot be found in the text to restore it ("Secretory
Of State For Justice And Lord Chancellor" stays a node of its own).

## What the comparison showed

Run on 2026-12-06 with `gpt-5.4-mini` on all 650 MPs: 646 have extracted facts (four articles
gave none) and plain search had 1,386 chunks. The full `data/compare.md` is not committed; run
stage 7 to make your own. The graph's lists were checked against the article text: each of the
30 MPs it names for question 1 has the LSE in their article.

| # | Kind | Question | Graph | Plain search |
|---|---|---|---|---|
| 1 | Everyone with one connection | Which MPs studied at the London School of Economics? | 30 MPs, all supported by their articles | 2 of them (Ed Miliband, Matthew Pennycook) |
| 2 | Everyone with one connection | Which MPs worked for UNISON? | 9 MPs | none (found only that Jeremy Corbyn is sponsored by UNISON) |
| 3 | Counting | How many MPs studied at King's College London? | 21 | "one": Gareth Thomas |
| 4 | Two connections | Which MPs both studied at the University of Leeds and were councillors on Leeds City Council? | 4 MPs | 1 of the 4 (Mark Sewards) |
| 5 | Two connections | Which Labour MPs were councillors and later held a Treasury post? | partly: 20 MPs, but it did not check "later" (and said so), matched any post with "Treasury" in its name, and includes Mary Creagh's wrong post | partly: Stephen Timms, right, and no others |
| 6 | Path | What links Yvette Cooper and Rachel Reeves? | right: both studied at the LSE | right, a different link: both held Treasury roles on Labour's front bench |
| 7 | One MP's fact | Where did John Whittingdale study? | right | right |
| 8 | Free text | Why was Diane Abbott suspended from the Labour Party in 2023? | said the graph does not hold it | right |

The graph wins whenever the answer is spread over many articles. Plain search sees only 8
passages out of 1,386, so to "How many MPs studied at King's College London?" it answered "one",
the MP it happened to retrieve, while the graph counted 21 with `count(DISTINCT m)`. The gap
grows with the data: on the first 269 MPs the same questions gave 12 and 10 where the full graph
gives 30 and 21, and plain search found one or two both times. Plain search wins when the answer
is a reason or a story: the graph has no edge for "suspended over a letter to *The Observer*",
and the chat said so rather than guess.

Question 5 shows the graph's weak side. Its answer is only as good as the extraction (Mary
Creagh was PPS to the Chief Secretary to the Treasury, not the Chief Secretary), and it answered
a looser question than the one asked: its Cypher has no year comparison, and it matched posts by
the word "Treasury", which lets select committees in and leaves "Shadow Chancellor of the
Exchequer" out. Because the Cypher is printed, these slips are easy to spot. The last Lab query
above shows the stricter version.

The answers vary from run to run, even at temperature 0, and the model often needs a second try
at its Cypher: in this run question 5 took three failed queries before one that Memgraph
accepted.

## Left out on purpose

- Microsoft-style GraphRAG (communities and community summaries) and big-picture questions.
- Open-ended extraction: the graph holds only the four extracted kinds of fact plus party and
  constituency.
- Entity resolution beyond the simple merge rules: a college and its university stay separate.
- A vector database (numpy is enough for a few thousand chunks), Neo4j, a web UI, automatic
  scoring, incremental updates, and the crawled news files from `chat-jobs/`.

## Two warnings

- `langchain-experimental`, where `LLMGraphTransformer` lives, was sunset upstream in May 2026
  and its repository is archived. Version 0.4.2 still works and is pinned; stage 3 prints a
  deprecation warning.
- **Stage 4 empties whatever Memgraph database `MEMGRAPH_URL` points at** (`MATCH (n) DETACH
  DELETE n`) before loading. Do not point it at a database you care about.

## Tests

```
uv run pytest
```

Offline: no network, no keys, no database. The model, the embedder and the graph are stubs.

## Files

```
docker-compose.yml   Memgraph and Memgraph Lab
common.py            settings, paths, members, the graph connection
agent.py             the tool-calling loop (copied from chat-jobs)
stage1_fetch.py      Wikipedia article text       -> data/wiki/<member_id>.txt
stage2_chunk.py      articles cut into chunks     -> data/chunks.jsonl
stage3_extract.py    LLMGraphTransformer          -> data/extracted/<member_id>.json
stage4_graph.py      clean, merge, load           -> data/graph.json, Memgraph
stage5_index.py      embed the chunks             -> data/index.npz
plain_rag.py         plain search and answer
stage6_chat.py       the graph chat
stage7_compare.py    both systems on questions    -> data/compare.md
questions.txt        the questions for stage 7
data/house.json      the 650 MPs (committed; everything else in data/ is generated and ignored)
tests/
```
