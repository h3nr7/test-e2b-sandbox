# graph-rag

The fourth spike ([H3N-285](https://linear.app/h3nr7/issue/H3N-285)). It builds a small
GraphRAG over the 650 UK MPs: a knowledge graph made from Parliament's data and the MPs'
Wikipedia articles, and a terminal chat that answers questions by querying that graph. A plain
text-search RAG is built alongside, so the two can be compared on the same questions.

Each step is its own stage and leaves a file you can open, so you can see how text turns into a
graph. Each stage has its own README; this one is the summary and the index. It's a learning
demo, not something to keep, and shares no code with the other spikes.

## GraphRAG in a paragraph

Plain RAG (retrieval-augmented generation) cuts documents into chunks, turns each chunk into an
embedding (a list of numbers that captures its meaning), and for each question finds the few
chunks whose embeddings are closest to the question's. A model then answers from those chunks.
That works well when the answer sits in one or two passages. It fails when the answer is spread
across many documents ("which MPs studied at the LSE?" needs every MP's article), or needs
counting or joining facts.

GraphRAG reads the documents once, ahead of time, and pulls out facts as nodes and edges
(`Rachel Reeves -STUDIED_AT-> London School of Economics`). Those go into a graph database. At
question time the model writes a query against the graph instead of reading passages, so it can
list, count and follow links across all the documents at once. The price is an extraction step
that can be wrong, and a graph that only holds the kinds of facts you chose to extract.

## The stages

| Stage | README | Script | Makes | Model calls |
|---|---|---|---|---|
| 1 | [Fetch the Wikipedia articles](STAGE1_README.md) | `stage1_fetch.py` | `data/wiki/<member_id>.txt` | none |
| 2 | [Cut the articles into chunks](STAGE2_README.md) | `stage2_chunk.py` | `data/chunks.jsonl` | none |
| 3 | [Extract facts with LLMGraphTransformer](STAGE3_README.md) | `stage3_extract.py` | `data/extracted/<member_id>.json` | one per chunk |
| 4 | [Clean the facts and load them into Memgraph](STAGE4_README.md) | `stage4_graph.py` | `data/graph.json`, the Memgraph graph | none |
| 5 | [Embed the chunks for plain search](STAGE5_README.md) | `stage5_index.py`, `plain_rag.py` | `data/index.npz` | embeddings; one per question |
| 6 | [Chat with the graph](STAGE6_README.md) | `stage6_chat.py` | answers in the terminal | 2 to 8 per message |
| 7 | [Compare the graph with plain search](STAGE7_README.md) | `stage7_compare.py` | `data/compare.md` | per question, both routes |

Each stage README says what the stage does, why, what to look at, what it costs, and what it
showed on the full run of 650 MPs. Some also explain an idea in depth:

- **Stage 3:** the kinds of mistake the model makes when it extracts facts, what to use now that
  `LLMGraphTransformer` is sunset, and whether TypeSafe Jev could do the job.
- **Stage 4:** what Memgraph is and where it sits, how it uses memory and keeps its state, the
  graph's schema, the cleaning rules, and how to run Memgraph Lab.
- **Stage 5:** what an embedding model is, why it's a similarity search and not a lookup,
  alternatives to OpenAI, and keeping the vectors in a database (Memgraph or Chroma) instead of a
  file.

The comparison of storage choices across the whole spike (Memgraph, Neo4j, Postgres, Chroma, a
file) is in [Choosing where the data lives](#choosing-where-the-data-lives), below.
- **Stage 6:** one question traced through both routes, what you can ask, and ways to combine the
  routes.
- **Stage 7:** the results, harder questions, and the pros and cons of each route.

## How the pieces fit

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

After stage 2 there are two separate routes that never call each other:

- **The graph route (stages 3, 4 and 6)** uses `gpt-5.4-mini` to extract facts, stores them in
  Memgraph, and has `gpt-5.4-mini` write Cypher against them at question time.
- **The plain-search route (stage 5)** uses `text-embedding-3-small` to embed the chunks, finds
  the 8 closest to the question with numpy, and has `gpt-5.4-mini` answer from them.

| | Graph route | Plain-search route |
|---|---|---|
| `gpt-5.4-mini` | Yes: extracts facts, writes Cypher, answers | Yes: answers |
| `text-embedding-3-small` | No | Yes |
| Memgraph | Yes | No |

They meet only in the chat's `/plain` command and in stage 7, which asks both the same questions.

## Setup

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Docker.

1. Keys go in the repo root's `.env` (one level above this folder), shared with the other spikes.
   This spike needs only `OPENAI_API_KEY`. Optional: `OPENAI_MODEL` (default `gpt-5.4-mini`),
   `MEMGRAPH_URL` (default `bolt://localhost:7687`), and `WIKI_CONTACT` (see
   [stage 1](STAGE1_README.md#cost)).
2. Start Memgraph and Memgraph Lab:

   ```
   cd graph-rag
   docker compose up -d
   ```

   Memgraph listens on `bolt://localhost:7687`. Lab, a browser UI where you can type Cypher and
   see the graph drawn, is at http://localhost:3000. Both are bound to 127.0.0.1 only.
   `docker compose down` stops them; the data stays in a Docker volume.

Every command runs from `graph-rag/`. Each stage prints what it made. If something it needs is
missing, it stops with one `[error]` line that names the stage to run first.

## Quick start

To try it small, use `--limit 20` on stages 1 and 3. Every later stage uses whatever the earlier
ones produced.

```
uv run stage1_fetch.py --limit 20
uv run stage2_chunk.py
uv run stage3_extract.py --limit 20
uv run stage4_graph.py
uv run stage5_index.py
uv run stage6_chat.py
uv run stage7_compare.py
```

## What we found

On all 650 MPs (details in [stage 7](STAGE7_README.md)):

- **The graph wins when the answer is spread over many articles.** "Which MPs studied at the
  LSE?": 30 from the graph, 2 from plain search. "How many studied at King's College London?":
  21 against "one".
- **Plain search wins on reasons and stories.** "Why was Diane Abbott suspended?" isn't stored as
  an edge, so the graph can't answer it.
- **When the graph is wrong, it doesn't look wrong.** A mistake made at extraction or in the
  Cypher comes back as a clean, confident list. When plain search misses, it usually says the
  passages don't say.
- **Harder questions widen the gap and the risk.** Ranking, grouping and hops through a shared
  node are out of plain search's reach entirely, but they're also where the graph's query and
  naming slips multiply.

## Choosing where the data lives

The spike keeps the graph in Memgraph and the vectors in a numpy file. This section compares
those choices with the alternatives in general. The details for this spike are in
[stage 4](STAGE4_README.md#memory-and-state-how-memgraph-holds-the-graph) (Memgraph's memory and
state) and [stage 5](STAGE5_README.md#keeping-the-vectors-in-a-database) (vectors in a database,
Memgraph's vector index, Chroma).

### A map of the options

Two things decide a storage choice: what kind of data it is, and how heavy a tool you need.

| | In-process: a library or file | Server, data in RAM | Server, data on disk |
|---|---|---|---|
| **Vectors** | `.npz` + numpy, Chroma (embedded) | Chroma server | pgvector, Qdrant |
| **Graph** | networkx (a Python graph library) | Memgraph | Neo4j |
| **Tables** | SQLite | | Postgres |

Moving **along a row** is the same kind of data in a heavier tool: `.npz` → Chroma → pgvector,
networkx → Memgraph → Neo4j, SQLite → Postgres. Moving **down a column**, towards Postgres, is a
different kind of change: from a specialist database to one general database that does
everything adequately.

So "Chroma → Postgres is like Memgraph → Neo4j" is only partly true:

- **The same:** both moves go from data held in memory to data on disk with a cache, so both cope
  with data larger than RAM.
- **Different:** Chroma → Postgres also goes from a specialist to a general database, and usually
  from an embedded library to a server. Memgraph and Neo4j are both graph servers, so neither
  step happens. The closer match for Chroma → Postgres is **SQLite → Postgres**.
- **Different reasons to move:** Chroma → Postgres is usually about consolidation (vectors in the
  same database, transactions and backups as the rest of your data). Memgraph → Neo4j is usually
  about data larger than RAM, or Neo4j's ecosystem. It isn't about speed: for a graph that fits
  in memory, Memgraph is typically the faster of the two.

### When Memgraph stops being the right choice

Mainly when the data no longer fits comfortably in one machine's RAM. Below that, the reasons to
change are workload and operations, not scale.

1. **Data outgrows RAM.** Memgraph holds the whole graph and its indexes in memory. Tens of GB is
   easy; hundreds of GB needs large, expensive machines; data that grows without a ceiling hits
   the wall eventually. Neo4j and Postgres store data on disk and cache the frequently used part,
   so a graph much larger than RAM still works, more slowly for the uncached parts.
2. **Restarts take too long.** Memgraph rebuilds memory from disk on every start, so recovery time
   grows with the data. Disk-based databases are usable almost as soon as they start.
3. **You need high availability.** Memgraph has replicas, but automatic failover is an Enterprise
   feature, as is Neo4j's clustering. A managed service (Neo4j AuraDB, Memgraph Cloud, Postgres on
   any cloud) may settle this. All three accept writes on one main server only, so heavy writes
   alone aren't a reason to switch between them.
4. **The workload isn't really graph-shaped.** If most queries are lookups, filters and joins over
   tables, with relationships one or two hops deep, Postgres does it, pgvector handles the
   embeddings, and recursive SQL or the Apache AGE extension (which adds Cypher) covers light graph
   queries. Deep traversals over many hops are where Postgres slows down.
5. **Ecosystem and team.** Neo4j has the most mature graph tools and the most people who know
   Cypher. Postgres is what most teams already run, back up and monitor. Memgraph's strengths are
   fast in-memory traversals and streaming input (for example from Kafka).

| Signal | Memgraph | Neo4j | Postgres (with pgvector, maybe AGE) |
|---|---|---|---|
| Graph fits in RAM, fast traversals needed | Best fit | Fine | Weak for deep traversals |
| Graph much larger than RAM | Hits its limit | Built for it | Built for it |
| Mostly tables, shallow relationships, vectors | Overkill | Overkill | Best fit |
| Streaming updates, real-time graph analysis | Strong | Fine | Weak |
| Ecosystem, tools, available skills | Smaller | Largest for graphs | Largest overall |
| Restart time with large data | Grows with size | Quick | Quick |

### Where the state lives

| Option | State | Running several copies of the app |
|---|---|---|
| `.npz` | A read-only file | Easiest: bake the file into the image, and every copy is stateless and identical. An update means a redeploy |
| Chroma, embedded | A local folder used by one process | Each copy has its own folder, and writes don't sync. For several copies, run Chroma's server, which then holds the state |
| Memgraph | One server with a volume | The app copies are stateless clients of one stateful database. Scaling Memgraph itself means replication |

That's the usual production shape: stateless app containers in front of a stateful database with
a volume and backups, or a managed service. For read-only data that changes only when you
rebuild it, like this spike's index, a file baked into the image is the simplest deployment of
all.

### For this project

The spike's graph uses 111 MiB. A much bigger version, with every MP since 1801, every article
chunked, years of news per member and vectors on every chunk, is millions of chunks: roughly 15 to
20 GB by the stage 5 estimate, which fits on one ordinary server. Memgraph wouldn't be the
bottleneck.

What's more likely to force a change is shape, not size. A real product would probably make
**Postgres the source of truth** (members, articles, chunks and vectors, with backups and familiar
tools) and treat the **graph as a derived index**, rebuilt from it the way stage 4 rebuilds
Memgraph from `data/`. Because the graph can always be rebuilt, the choice of graph database
matters less: moving from Memgraph to Neo4j means rewriting stage 4's load and the
Memgraph-specific Cypher (`*BFS`, `vector_search`), not migrating data.

In short: Memgraph until the graph won't fit in RAM, or until you need failover you can't get
managed; Neo4j when the graph is bigger than RAM or you want its ecosystem; Postgres when the data
is mostly tables and the graph is a feature, not the core.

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
  deprecation warning. [Stage 3](STAGE3_README.md#llmgraphtransformer-is-sunset-what-to-use-instead)
  covers the alternatives.
- **Stage 4 empties whatever Memgraph database `MEMGRAPH_URL` points at** (`MATCH (n) DETACH
  DELETE n`) before loading. Don't point it at a database you care about.

## Tests

```
uv run pytest
```

Offline: no network, no keys, no database. The model, the embedder and the graph are stubs.

## Files

```
README.md            this summary and index
STAGE1_README.md ... STAGE7_README.md   one README per stage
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

Design and plan: `../docs/plans/2026-12-06-graph-rag-*.md`.
