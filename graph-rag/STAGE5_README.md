# Stage 5: embed the chunks for plain search ([`stage5_index.py`](stage5_index.py), [`plain_rag.py`](plain_rag.py))

[← Stage 4: clean and load](STAGE4_README.md) · [Index](README.md) · [Stage 6: chat →](STAGE6_README.md)

```
uv run stage5_index.py
uv run plain_rag.py "Where did John Whittingdale study?"
```

## What it does

`stage5_index.py` embeds each chunk (`"<MP name>\n\n<chunk text>"`) with
`text-embedding-3-small`, 100 chunks per request. It scales each vector to length 1 and saves the
chunk ids and vectors in `data/index.npz`.

`plain_rag.py` is plain search on its own:

1. It embeds the question with the same model.
2. It compares that vector with every chunk vector (a numpy dot product, which is the cosine
   similarity because every vector has length 1) and keeps the 8 highest.
3. It makes one model call (`gpt-5.4-mini`) that may answer only from those 8 passages, citing
   them by id.

There's no vector database: for 1,386 chunks, numpy does the search in about 10 lines.

## Why

It's the baseline: ordinary RAG over the same chunks, so you can see what the graph adds and what
it loses. **Memgraph isn't involved anywhere in this route,** and the embedding model isn't used
by the graph route.

## Look at

The 8 hits `plain_rag.py` prints, with their scores, before the answer.

## Cost

One embedding request per 100 chunks: 855 chunks took about 5 seconds. Each `plain_rag.py` question
is one embedding and one model call.

## What an embedding model is

`text-embedding-3-small` is a model, but not a chat model. It's a separate model with its own
endpoint, built from the same kind of neural network (a transformer) but trained for a different
job:

| | Chat LLM (`gpt-5.4-mini`) | Embedding model (`text-embedding-3-small`) |
|---|---|---|
| What it does with text | Reads it, then predicts the next word, again and again | Reads it once |
| What it returns | New text | One list of 1,536 numbers |
| Endpoint | `/v1/chat/completions` | `/v1/embeddings` |
| Cost | Much higher, and you pay for output too | Very low: about $0.02 per million tokens |

An embedding model is trained so that texts with similar meaning get vectors close together.
"Studied at the LSE" and "a graduate of the London School of Economics" land near each other,
even though they share almost no words. A rough picture: it's the "reading" half of a language
model without the "writing" half. OpenAI hasn't published how this model is built, so treat that
as an analogy.

## It's a similarity search, not a lookup

A hash map gives an exact match: you need the exact key, and you get one value. Embeddings rank
by closeness instead:

```
data/index.npz
  chunk id   vector (1,536 numbers)      ->  chunk text in data/chunks.jsonl
  206:0      [0.012, -0.044, ...]            "David Lammy was born in ..."
  249:0      [0.031,  0.007, ...]            "Geoffrey Clifton-Brown ..."
```

The id-to-text step is a plain lookup. The search itself is "which chunks are nearest in
meaning", and it can match chunks that share none of your words. That's what embeddings give you
that a hash map can't.

Its limits show up in stage 7:

- **Only 8 chunks reach the model.** A question whose answer is spread over 30 articles can't be
  answered from 8 passages.
- **Close in meaning isn't the same as relevant.** For "which MPs studied at the LSE?", 3 of the 8
  chunks were David Lammy's, about his education at SOAS and Harvard: close, but no answer.

## Alternatives to OpenAI

Both models can be swapped on their own.

**Embeddings:**
- **Voyage AI**: Anthropic recommends it (Anthropic has no embedding model of its own).
- **Cohere**, **Google Gemini** and **Mistral** all have embedding APIs.
- **Local and free:** BGE, nomic-embed-text or E5, run with Ollama or sentence-transformers. On a
  few thousand chunks they're fast enough on a CPU, and nothing leaves your machine.

**The chat model:**
- **Claude** through `langchain-anthropic` (`claude-haiku-5-5` is the cheap counterpart of
  `gpt-5.4-mini`), or Gemini or Mistral the same way.
- **A local model** behind vLLM or Ollama. Small local models are noticeably worse at writing
  valid Cypher than hosted ones, which matters for stage 6.

Switching is mostly a change in `common.py` plus a new dependency.

## Keeping the vectors in a database

### What the `.npz` file is

`data/index.npz` holds two arrays: `ids`, the 1,386 chunk ids such as `"39:0"`, and `vectors`, a
1,386 × 1,536 grid of numbers (about 8.5 MB). `plain_rag.py` loads both into memory and compares
the question's vector with every row: an exact, brute-force search. The chunk text stays in
`data/chunks.jsonl`. At this size that takes milliseconds, which is why the spike has no
database for it.

### What a database changes

| | `.npz` file | Vector index in a database |
|---|---|---|
| Search | Exact: compares every vector | Approximate: an index (usually HNSW) jumps to likely neighbours. Much faster at millions of vectors; it can occasionally miss a true neighbour |
| Scale | Must fit in memory; fine to about a million chunks | Built for millions or more |
| Updates | Rewrite the whole file | Add or delete one chunk |
| Filters | Write them in numpy yourself | "Only Labour MPs' chunks" is part of the query |
| Sharing | One process reads a file | Any client can query it |
| Moving parts | None | A server or library, an index, its settings |

The embedding model doesn't change either way: Python still calls `text-embedding-3-small`. The
database only stores the vectors and searches them.

### In Memgraph

Memgraph, already running for the graph, has a vector index. Each chunk becomes a node that
carries its text and its vector. This syntax was tested on Memgraph 3.14, in a throwaway
container with 3-number vectors:

```cypher
-- once: the index (1,536 numbers per vector, cosine similarity)
CREATE VECTOR INDEX chunk_vectors ON :Chunk(embedding)
WITH CONFIG {"dimension": 1536, "capacity": 2000, "metric": "cos"};

-- this stage: one node per chunk, written in batches with UNWIND
CREATE (:Chunk {id: "39:0", name: "John Whittingdale", text: "...", embedding: [0.012, -0.044, ...]});

-- plain search: the 8 nearest chunks to the question's vector
CALL vector_search.search("chunk_vectors", 8, $question_vector)
YIELD node, similarity
RETURN node.id, node.name, node.text, similarity;
```

`SHOW VECTOR INDEX INFO` lists the index. `capacity` must be set; Memgraph rounded a capacity of
100 up to 256.

**The real gain: chunks join the graph.** In Memgraph, a chunk can be linked to its MP with
`(MP)-[:HAS_CHUNK]->(Chunk)`, and every extracted edge already records its chunk id in `source`.
One query can then find the chunks nearest the question, walk to their MPs, and return those MPs'
graph facts. That's the hybrid in [stage 6](STAGE6_README.md#combining-the-two-routes), and it's
how a graph answer could quote its source text, the fix [stage 7](STAGE7_README.md#pros-and-cons)
points to. (The joined query is a sketch; it hasn't been run.)

What would have to change in the spike:

- **Stage 4 wipes the whole database,** so the chunks would go with it. Either rerun stage 5 after
  every stage 4, or have stage 4 delete only non-Chunk nodes.
- **The chat's read-only guard blocks `CALL`,** which vector search needs. Plain search would call
  the database itself, or the chat would get a separate `search_chunks` tool.
- **The two routes stop being separate.** Memgraph would serve both, which is more realistic but
  makes the side-by-side comparison less clean.
- **Memory:** about 15 to 20 KB per chunk once the vector, its copy in the index and the text are
  counted. That's roughly 25 MB for these 1,386 chunks, and 15 to 20 GB for a million. These are
  estimates, not measurements. See [stage 4](STAGE4_README.md#memory-and-state-how-memgraph-holds-the-graph)
  for how Memgraph uses memory.

### In Chroma

Chroma is a vector store that usually runs embedded: a library inside your program that saves to
a local folder, with no server. Over `.npz` it gives you:

- **Text, metadata and vectors in one record,** instead of an `.npz` file and a `.jsonl` file
  joined by id in code:

  ```python
  import chromadb

  client = chromadb.PersistentClient(path="data/chroma")   # a local folder, no server
  chunks = client.get_or_create_collection("chunks")
  chunks.add(
      ids=["39:0", ...],
      embeddings=[[0.012, -0.044, ...], ...],
      documents=["John Whittingdale was educated at ...", ...],
      metadatas=[{"member_id": 39, "name": "John Whittingdale", "party": "Conservative"}, ...],
  )
  ```

- **Filters in the search:**
  `chunks.query(query_embeddings=[question_vector], n_results=8, where={"party": "Labour"})`.
- **Updates without a rebuild:** `add`, `upsert` and `delete` change single chunks. With `.npz`,
  re-fetching one MP's article means rewriting the whole file.
- **Scale without code changes:** an approximate index, and a server mode for later.
- **Embedding for you:** given an embedding function, `add(documents=…)` and
  `query(query_texts=…)` call the embedding model themselves. That's convenient, but it hides the
  step this stage exists to show.
- **LangChain support** through `langchain-chroma`.

What `.npz` still does better here: you can see every step (a dot product and a sort, and
`np.load` shows the numbers), results are exact, there's no speed difference at 1,386 chunks, and
there's no dependency.

One detail if you switch: Chroma's default distance is L2 (straight-line distance), not cosine.
This stage scales every vector to length 1, and for such vectors both distances rank results in
the same order, so the default gives the same results.

### Which to use

| Use | When |
|---|---|
| `.npz` | Learning how vector search works; small, fixed data; nothing to filter |
| Chroma | Filters (party, year), updates to single chunks, or more data, without running a server |
| Memgraph's vector index | Chunks joined to the graph: hybrid search and source quotes |

For this spike, Chroma would mostly add tidiness; its one useful feature here is the party filter.
Memgraph is the more useful next step, because joining chunks to the graph fixes problems stage 7
found. For how these choices compare beyond this stage, including Postgres and Neo4j, see
"Choosing where the data lives" in the [main README](README.md#choosing-where-the-data-lives).
