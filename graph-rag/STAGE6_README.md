# Stage 6: chat with the graph ([`stage6_chat.py`](stage6_chat.py))

[← Stage 5: index](STAGE5_README.md) · [Index](README.md) · [Stage 7: compare →](STAGE7_README.md)

```
uv run stage6_chat.py
```

| Type | To |
|---|---|
| a question | ask the graph (Memgraph) |
| `/plain <question>` | ask plain search instead (stage 5) |
| `/quit` or Ctrl-D | end |

Piped input works too, one message per line:

```
printf 'Which MPs worked for UNISON?\n/plain Which MPs worked for UNISON?\n/quit\n' | uv run stage6_chat.py
```

## What it does

Each message goes to a LangGraph tool-calling loop (at most 8 model turns per message) that has
two tools. Both are Memgraph queries:

- **`find_nodes(text)`** finds nodes whose name contains the text, ignoring case, best connected
  first. It's a plain text match (`toLower(n.name) CONTAINS toLower($text)`), not an embedding
  search. The model uses it to learn the exact stored name ("LSE" is stored as "London School of
  Economics").
- **`run_cypher(query)`** runs one read-only Cypher query the model wrote, and returns up to 50
  rows. A database error goes back to the model as text, so it can fix its query.

The system prompt holds the schema, some notes on Memgraph's Cypher, and the rules: look names up
first, answer only from query results, never from memory, and say so when the graph has nothing.
Every lookup is printed as a `[tool]` line before the answer. The chat remembers the
conversation, so follow-up questions work.

### The read-only guard

`run_cypher` refuses a query unless it starts with MATCH, OPTIONAL MATCH, WITH, UNWIND, RETURN or
SHOW. It also refuses one that holds a hexadecimal number, or any of these words in any case,
even right after a number (`0SET`) but not inside a longer word (`offset`): CREATE, MERGE, SET,
DELETE, DETACH, REMOVE, DROP, LOAD, CALL, FOREACH, and Memgraph's ALTER, GRANT, REVOKE, DENY,
TERMINATE, STORAGE, RECOVER, FREE, ANALYZE, LOCK, UNLOCK, REGISTER.

A word filter is a first line of defence for a demo, not a security boundary. If anything ever
gets through, stage 4 rebuilds the graph.

## Why

This is the "retrieval" in GraphRAG: instead of reading passages, the model writes a query, and
the database walks the edges.

## Look at

The `[tool]` lines. The Cypher is the whole story of how the graph was walked; copy it into
Memgraph Lab to see the same result drawn.

## Cost

Two to eight model calls per message, usually three (`find_nodes`, `run_cypher`, the answer). A
few seconds each.

## One question, both routes

A real run on the full graph:

```
> Which MPs worked for UNISON?
[tool] find_nodes: UNISON
       -> 3 nodes
[tool] run_cypher: MATCH (m:MP)-[:WORKED_AT]->(e:Employer {name:'UNISON'}) RETURN DISTINCT m.name AS mp ORDER BY mp
       -> 9 rows
[chat] The MPs who worked for UNISON are:
- Alex Norris
- Angela Rayner
...
- Sharon Hodgson
> /plain Which MPs worked for UNISON?
[hits] 8 passages: 4082:4 Lisa Nandy, 178:2 John McDonnell, 4786:1 Zarah Sultana, 178:0 John McDonnell, 185:5 Jeremy Corbyn, ...
[plain] The passages say Jeremy Corbyn is sponsored by UNISON, but they do not say any MP "worked for" UNISON. ...
```

**Graph route:**

1. GPT reads the question and decides it needs the UNISON node.
2. `find_nodes` searches Memgraph's node names as text and finds 3 that contain "UNISON". GPT
   learns the exact stored name, `UNISON`, and that it's an Employer.
3. GPT writes Cypher, and Memgraph follows every `WORKED_AT` edge into that node: 9 MPs. No
   embeddings and no article text are involved; the facts were pulled out of the text back in
   stage 3.
4. GPT writes the answer from those 9 rows.

**Plain route:**

1. The question becomes 1,536 numbers.
2. numpy finds the 8 closest of the 1,386 chunk vectors: union-flavoured text about Nandy,
   McDonnell, Sultana and Corbyn. Memgraph isn't involved.
3. GPT reads those 8 chunks. None of the 9 UNISON MPs is in them, so it finds none, and says so.

## A follow-up question

From an earlier run with 269 articles loaded:

```
> which MPs studied at the London School of Economics?
[tool] find_nodes: London School of Economics
       -> 1 node
[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy {name:'London School of Economics'}) RETURN DISTINCT m.name AS mp ORDER BY mp
       -> 12 rows
[chat] ...
> and which of them are Labour?
[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(p:PlaceOfStudy {name:'London School of Economics'})-[:<--?]-(x) RETURN 1
       -> error: {neo4j_code: Memgraph.ClientError.MemgraphError.MemgraphError} {message: Invalid query. ...
[tool] run_cypher: MATCH (m:MP)-[:STUDIED_AT]->(:PlaceOfStudy {name:'London School of Economics'}), (m)-[:MEMBER_OF]->(party:Party {name:'Labour'}) RETURN DISTINCT m.name AS mp ORDER BY mp
       -> 7 rows
```

This shows two things: the model wrote a broken query, read the error and fixed it; and it used
the first question as context for the second.

## What you can ask

The graph can only answer from its node and edge types:

- **Nodes:** MP, Party, Constituency, PlaceOfStudy, Employer, Post, Council
- **Edges:** MEMBER_OF, REPRESENTS, STUDIED_AT, WORKED_AT, HELD_POST, COUNCILLOR_ON

| Kind | Example | Better route |
|---|---|---|
| Everyone with one connection | Which MPs studied at the LSE? | Graph |
| Counting | How many MPs studied at King's College London? | Graph |
| Two connections | Which MPs studied at Leeds **and** were Leeds councillors? | Graph |
| Hop through a shared node | Which other MPs worked where Rachel Reeves worked? | Graph |
| Ranking | Which universities have the most Labour MPs? | Graph |
| A path between two MPs | What links Yvette Cooper and Rachel Reeves? | Both |
| One MP's fact | Where did John Whittingdale study? | Both |
| Reasons, events, opinions | Why was Diane Abbott suspended in 2023? | `/plain`: "why" isn't stored as an edge |

Questions like "which Conservative MPs worked at McKinsey?" or "which MPs were councillors in
Camden?" suit the graph. For anything about reasons, dates of events or opinions, use `/plain`.

## Combining the two routes

Here you pick the route for each question. A real system wouldn't make you choose. The usual
ways to combine them, from simplest to most involved:

1. **Give the agent both as tools.** Add a `search_text` tool (plain search) next to `find_nodes`
   and `run_cypher`. GPT then uses Cypher for "which MPs…" and text search for "why…", or both,
   and writes one answer. About 15 lines here.
2. **Use embeddings to find the starting nodes.** Put an embedding on each node name and replace
   `find_nodes`' text match with a vector search, so "economics school in London" finds the LSE
   node. Memgraph has a vector index for this. Then walk the graph from there.
3. **Link each edge back to its source chunk** in Memgraph, so a graph answer can quote the text
   behind each fact. The chunk id is already on every edge as `source`.
