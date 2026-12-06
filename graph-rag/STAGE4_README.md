# Stage 4: clean the facts and load them into Memgraph ([`stage4_graph.py`](stage4_graph.py))

[← Stage 3: extract](STAGE3_README.md) · [Index](README.md) · [Stage 5: index →](STAGE5_README.md)

```
uv run stage4_graph.py              # clean, then load into Memgraph
uv run stage4_graph.py --no-load    # clean only: write data/graph.json and stop
```

## What it does

1. It cleans the extracted relationships (see "What cleaning removes" below) and writes them to
   `data/graph.json`, with a count for each rule.
2. It **empties the Memgraph database** (`MATCH (n) DETACH DELETE n`).
3. It loads all 650 MPs with their party and constituency from `house.json`, then the cleaned
   edges, using plain Cypher `UNWIND … CREATE` queries.

The load doesn't use the connector's `add_graph_documents()`, because that drops the years and
the source chunk.

**Stage 4 empties whatever Memgraph database `MEMGRAPH_URL` points at** before loading. Don't
point it at a database you care about.

## Why

The model's output is messy: wrong subjects, constituencies read as posts, the same university
spelt three ways. Cleaning it in code you can read keeps the graph honest.

## What Memgraph is, and where it sits

Memgraph is a graph database: it stores nodes and the edges between them, and answers Cypher
queries. It's a database, not a model. It stores facts and runs queries, but never "understands"
anything; all the language understanding comes from the GPT calls around it.

It's used by the graph route only:

- **This stage writes to it.**
- **Stage 6 (the chat) reads from it.** Both of the chat's tools are Memgraph queries.
- **Plain search (stage 5) never touches it.** The embeddings live in a numpy file, not in
  Memgraph. Memgraph has its own vector index, so they could live there; they're kept out so each
  route stays easy to see on its own.

Edges are stored as pointers between nodes. So once a query has found a node (say the LSE), every
MP connected to it is one hop away, without reading any text. That's why the graph can list and
count across all 650 articles at once.

## Memory and state: how Memgraph holds the graph

Read from the running container on 2026-12-06 with `SHOW STORAGE INFO` and `SHOW CONFIG`.

### The graph lives in RAM

The storage mode is `IN_MEMORY_TRANSACTIONAL`, Memgraph's default: every node, edge, property
and index is held in memory.

| Setting | Value here |
|---|---|
| Memory in use | 111 MiB, mostly the server's own baseline; the 4,732 nodes and 6,654 edges are a small part |
| Memory limit | `memory_limit = 0`, meaning the default: 90% of physical RAM, or 100% if there's swap (60.44 GiB on the machine this was measured on) |

So the limit is the machine's memory. Ways around it:

- **Smaller vectors,** if you store embeddings here (see [stage 5](STAGE5_README.md#keeping-the-vectors-in-a-database)):
  `text-embedding-3-small` accepts a `dimensions` parameter, so 512 numbers instead of 1,536 cut
  vector memory to a third, at some cost in accuracy.
- **Memgraph's `ON_DISK_TRANSACTIONAL` mode** keeps data on disk. It's slower and supports fewer
  features, so check the docs before relying on it.
- **A disk-based database:** see "Choosing where the data lives" in the [main README](README.md#choosing-where-the-data-lives).

### Stateful, but saved to disk

Memgraph is a server that holds data, so it isn't stateless. It does write the data to the
`memgraph-data` volume and reload it on start:

| Setting | Value | Meaning |
|---|---|---|
| `storage_snapshot_interval_sec` | 300 | A full snapshot to disk every 5 minutes |
| `storage_wal_enabled` | true | Every change is also appended to a write-ahead log, so changes since the last snapshot survive a crash |
| `storage_snapshot_on_exit` | true | A snapshot is taken on a clean shutdown |
| `data_recovery_on_startup` | true | On start, it rebuilds memory from the snapshot and the log |

So `docker compose down` and `up` brings the graph back. Two costs:

- **Startup time grows with the data,** because everything is reloaded into memory. At 111 MiB
  that's instant; at hundreds of GB it isn't.
- **Old snapshots and logs build up.** The data directory was 334 MB while the live data was 15.65
  MiB, because each stage 4 load leaves snapshots and logs behind.

In this spike the state is also disposable: everything in Memgraph can be rebuilt from `data/`
by running this stage again. That's the backup.

## Look at

- The printed counts, and the `stats` in `data/graph.json`: how much each rule removed.
- Memgraph Lab, with the queries below.
- To trace a fact back to its text, read an edge's `source` (say `163:0`) and run
  `grep '"id": "163:0"' data/chunks.jsonl`.

## Cost

No model calls. A few seconds.

## Result on the full run

5,883 raw relationships in, 5,354 kept.

```
nodes: Constituency 650, Council 297, Employer 1148, MP 650, Party 18, PlaceOfStudy 731, Post 1238
edges: COUNCILLOR_ON 462, HELD_POST 2075, MEMBER_OF 650, REPRESENTS 650, STUDIED_AT 1309, WORKED_AT 1508
```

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
absent when the text didn't give them. Every MP has a party and a constituency; only MPs whose
article went through stage 3 have the other four kinds of edge.

Names aren't fully merged:

- **Colleges are separate nodes from their universities** ("Balliol College, Oxford" and
  "University of Oxford").
- **One council can appear under two names** ("Camden Council" and "Camden London Borough
  Council").
- **Party names come from Parliament as they are,** so "Labour" and "Labour (Co-op)" are
  different Party nodes.

That's why the chat looks names up with `find_nodes` before it queries, and why counts grouped by
council or party can come out wrong (see stage 7).

## What cleaning removes, and why

The rules run in this order, and each is counted in `data/graph.json`:

| Rule | Removed or changed (650 articles) | Why |
|---|---|---|
| The source must be the article's MP (ignoring case and titles such as Sir, Dame, Dr) | 17 | The model sometimes records facts about a spouse, a predecessor or a rival. |
| Only the four relationship types | 0 | `strict_mode` already enforces this; the rule is a safety net. The node's label always follows from the type, whatever the model called it. |
| No constituency as a post or council | 275 | The model reads "MP for East Ham" as a post, or as a council seat. |
| A council must be named as one ("council" or "borough", not the Privy Council) | 137 | The model uses "councillor on" for any body an MP belonged to: all-party groups, the Shadow Cabinet, select committees. |
| Restore the text's own spelling | (not counted) | The model title-cases names: "Bbc Radio London", "University Of Edinburgh". Each name is looked up as a whole name, ignoring case, in the chunk it came from (a capitalised match first), and the text's spelling is used. |
| Merge names that differ only by case, punctuation, spacing or a leading "The", plus a short alias table ("Oxford University" becomes "University of Oxford") | 82 spellings merged | So one university is one node. |
| Years cut to four digits; exact duplicates dropped | 100 duplicates | "June 2010" becomes "2010"; one fact found in two chunks becomes one edge. |

What it can't fix: facts the model got wrong but that look right. Mary Creagh's article says she
was "the PPS to the Chief Secretary to the Treasury"; the graph says she *held* the post of Chief
Secretary to the Treasury. Some posts are still former constituencies ("Manchester Gorton"), and
a misspelt name can't be found in the text to restore it ("Secretory Of State For Justice And
Lord Chancellor" stays a node of its own).

## Run Memgraph Lab

Memgraph Lab is a browser UI for Memgraph: you type Cypher, and it shows the result as a table
or draws it as a graph. It runs as a second container next to Memgraph, from the same
`docker-compose.yml`.

### 1. Start it

```
cd graph-rag
docker compose up -d
docker compose ps
```

`docker compose ps` should list two running services:

| Service | Image | Port | What it is |
|---|---|---|---|
| `memgraph` | `memgraph/memgraph:3.14.0` | `127.0.0.1:7687` | the database (Bolt protocol), used by the stages |
| `lab` | `memgraph/lab:3.14.3` | `127.0.0.1:3000` | the browser UI |

Both ports are bound to 127.0.0.1, so they're reachable only from this machine.

### 2. Load the graph

Lab shows whatever is in Memgraph, so run stages 1 to 4 first (or at least stage 4, if
`data/extracted/` already exists). An empty database gives empty results, not an error.

### 3. Open and connect

Open http://localhost:3000. The compose file sets `QUICK_CONNECT_MG_HOST: memgraph` and
`QUICK_CONNECT_MG_PORT: "7687"` on the Lab container, so Lab offers a quick connect to the
database: click it, and you're in.

To connect by hand instead, use:

| Field | Value |
|---|---|
| Host | `memgraph` |
| Port | `7687` |
| Username, password | leave empty (this Memgraph has no authentication) |

The host is `memgraph`, not `localhost`. Lab connects from inside its own container, where
`localhost` means the Lab container itself; `memgraph` is the database container's name on the
network Docker Compose creates for both.

### 4. Run a query

Go to the query page, paste a query, and run it (the Run button, or Ctrl+Enter). Start with this
one, which checks the load worked; the counts should match what stage 4 printed:

```cypher
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS nodes ORDER BY label
```

How Lab shows a result:

- **A query that returns nodes and relationships** (`RETURN m, r, x`) is drawn as a graph. Click
  a node to see its properties; drag nodes to untangle the drawing.
- **A query that returns values** (`RETURN m.name, count(*)`) is shown as a table.
- **Large results draw slowly.** Add `LIMIT 100` while exploring; a drawing of a few thousand
  nodes is hard to read anyway.

### Things to know

- **Lab has no read-only guard.** Unlike the chat's `run_cypher`, it runs any query, including
  `CREATE` and `DELETE`. If you change or break the graph, run `uv run stage4_graph.py` to
  rebuild it.
- **Stopping:** `docker compose down` stops both containers; the graph stays in the
  `memgraph-data` volume and is there next time. `docker compose down -v` also deletes the volume
  and the graph with it.
- **Lab won't open:** check `docker compose ps`. If port 3000 is taken by something else, change
  the left side of `"127.0.0.1:3000:3000"` in `docker-compose.yml` (for example to `3001`) and
  open that port instead.
- **Lab can't connect:** check the host is `memgraph`, and read `docker compose logs memgraph`.
- **From another machine:** the ports are local only, so use an SSH tunnel,
  `ssh -L 3000:localhost:3000 <this machine>`, then open http://localhost:3000 on yours.

## Try it in Memgraph Lab

Paste these into Lab's query box. Memgraph's Cypher has no `shortestPath()`; a path is
`-[*BFS ..4]-`, and the part in brackets after it can filter which edges the path may use. Every
`[tool] run_cypher` line the chat prints in stage 6 can be pasted here too, to see the same
result drawn.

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

The shortest link between two MPs that isn't their party (return `p` instead to see it drawn):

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
