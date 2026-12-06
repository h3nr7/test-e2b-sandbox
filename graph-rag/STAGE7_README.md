# Stage 7: compare the graph with plain search ([`stage7_compare.py`](stage7_compare.py))

[← Stage 6: chat](STAGE6_README.md) · [Index](README.md)

```
uv run stage7_compare.py
```

## What it does

It reads `questions.txt` (one question per line; blank lines and `#` lines are skipped). Each
question goes through the graph chat, with a fresh conversation each, and through plain search.
It prints both and writes `data/compare.md`: for each question, the graph's lookups and answer,
then the chunks plain search used (with their scores) and its answer.

It doesn't combine the two into one answer, and nothing is scored; you read it.

## Why

To see, on the same questions, where a graph helps and where it doesn't.

## Look at

`data/compare.md`. It isn't committed; run this stage to make your own.

## Cost

8 questions took about 30 seconds. Per question: one embedding and one model call for plain
search, and two to eight model calls for the graph.

## The results

Run on 2026-12-06 with `gpt-5.4-mini` on all 650 MPs: 646 have extracted facts, and plain search
had 1,386 chunks. The graph's lists were checked against the article text: each of the 30 MPs it
names for question 1 has the LSE in their article.

| # | Kind | Question | Graph | Plain search |
|---|---|---|---|---|
| 1 | Everyone with one connection | Which MPs studied at the London School of Economics? | 30 MPs, all supported by their articles | 2 of them (Ed Miliband, Matthew Pennycook) |
| 2 | Everyone with one connection | Which MPs worked for UNISON? | 9 MPs | none (found only that Jeremy Corbyn is sponsored by UNISON) |
| 3 | Counting | How many MPs studied at King's College London? | 21 | "one": Gareth Thomas |
| 4 | Two connections | Which MPs both studied at the University of Leeds and were councillors on Leeds City Council? | 4 MPs | 1 of the 4 (Mark Sewards) |
| 5 | Two connections | Which Labour MPs were councillors and later held a Treasury post? | partly: 20 MPs, after 3 failed queries; didn't check "later" (and said so), and includes Mary Creagh's wrong post | partly: Stephen Timms, right, with reasons for rejecting the others |
| 6 | Path | What links Yvette Cooper and Rachel Reeves? | right: both studied at the LSE | right, a different link: both held Treasury roles |
| 7 | One MP's fact | Where did John Whittingdale study? | right | right, with a citation |
| 8 | Free text | Why was Diane Abbott suspended from the Labour Party in 2023? | said the graph doesn't hold it | right, with citations |

## What the results show

- **Plain search hits a ceiling of 8 passages.** Questions 1 to 4 have answers spread across 4 to
  30 articles, and plain search sees 8 chunks out of 1,386, so it can't list or count. For "how
  many studied at King's College London?" it answered "one": the MP it happened to retrieve. The
  graph counted 21 with `count(DISTINCT m)`. The gap grows with the data: on the first 269 MPs
  the graph found 12 and 10 for questions 1 and 3; plain search found one or two both times.
- **Close in meaning isn't the same as relevant.** For question 1, 3 of the 8 chunks were David
  Lammy's, about his education elsewhere. The scores show it: 0.40 to 0.55 on list questions,
  against 0.65 to 0.77 when the answer sits in one MP's article (questions 7 and 8).
- **The graph knows only its schema.** Question 8 needs a reason and an event, and there's no
  edge type for either. The chat said so rather than guess.
- **The graph loses time order unless it's stored.** "Later held" in question 5 needs years on
  both edges, and many edges have none. It also matched posts by the word "Treasury", which lets
  select committees in and leaves "Shadow Chancellor of the Exchequer" out. The last Lab query in
  [stage 4](STAGE4_README.md#try-it-in-memgraph-lab) shows the stricter version.
- **GPT has to write valid Cypher.** Question 5 took 4 attempts: a made-up `?` syntax, then two
  unbound-variable errors. It recovered because errors go back to it, but each retry is another
  model call.
- **Different routes find different truths.** In question 6 the graph found a structural link
  (the same university). Plain search found the narrative link (both Treasury roles), which a
  person would probably call the more meaningful one.
- **Answers vary from run to run,** even at temperature 0.

## Harder questions

The 8 questions include some "complex" ones (questions 4 to 6), but not the kinds that favour a
graph most. These three were run through the chat on 2026-12-06. They aren't in `questions.txt`.

| Question | Kind | Graph | Plain search |
|---|---|---|---|
| Which 5 universities have the most Labour MPs among their alumni? | Ranking over the whole data | LSE 19, Leeds 13, Manchester 11, KCL 10, but ranked "no place of study (47)" first | "The passages don't contain enough to rank" |
| Which other MPs worked at the same employer as Rachel Reeves? | A hop through a shared node | Bank of England: Alistair Strathern and Luke Charters | Found Reeves' employers, but no other MPs |
| Which councils have had councillors who are now MPs for more than one party? | Grouping across parties | 48 councils, such as Belfast (DUP, Sinn Féin, SDLP) | "Each passage shows one party", so none |

Plain search can't answer any of these, however good its embeddings: each answer is a
calculation over hundreds of articles.

The graph answered all three, but the answers show how it fails on complex questions:

- **A wrong query gives a confident wrong answer.** In the first question GPT wrote
  `OPTIONAL MATCH`, which keeps the 47 Labour MPs with no place of study as a blank row. Its fix
  was in the wrong place, so it reported "no listed place of study" as the top university. The
  true fifth place, a tie between Birmingham and Edinburgh on 9, is missing.
- **The data model leaks into the answer.** "Labour" and "Labour (Co-op)" are different Party
  nodes, so Leeds City Council counts as "more than one party" partly because of that split.
- **Name variants split counts.** "Camden Council" and "Camden London Borough Council" are two
  nodes, so anything counted by council comes out too low.
- **Shared links can be missed.** Reeves also worked at HBOS, but no other MP has an edge to that
  node, so if another MP's article spelt it differently the link was lost.

So the graph handles complex questions better, but the more joins, groupings or optional steps a
question needs, the more places GPT's Cypher or the data's naming can slip, and nothing in the
answer says it slipped.

## Pros and cons

| | Graph RAG | Plain RAG |
|---|---|---|
| **Good at** | Complete lists, counts, "A and B", hops through shared nodes, ranking, paths | Anything in the text: reasons, events, context |
| **Shows its working** | The exact Cypher query and row count | The source passages, cited inline |
| **Build cost** | High: stage 3 sends every chunk to GPT, then needs the stage 4 cleaning rules | Low: one embedding call per 100 chunks |
| **Query cost** | 2 to 8 model calls (the tool loop) | 1 embedding and 1 model call |
| **Weak points** | Facts outside the schema are invisible. Extraction errors are baked in, with no link back to the text. Name variants. Query-writing errors | The 8-passage cap. Lookalike chunks crowding out real answers. Facts that need two articles at once |
| **When it's wrong** | Confidently, with a clean-looking list | Usually says "the passages don't say" |

The last row matters most. When plain search misses, it tends to say so. When the graph is
wrong, the answer looks just as authoritative as when it's right, because the error happened at
extraction (stage 3) or in the query, and the chat never sees the source text. Fact-checking
each edge against its source chunk, or loading the chunk text into Memgraph next to each edge,
would be the next fix. [Stage 6](STAGE6_README.md#combining-the-two-routes) lists ways to combine
the two routes.

## Not tested: global questions

"What are the common career routes into Parliament?" or "how do Conservative and Labour MPs'
backgrounds differ?" ask about patterns, not facts. Microsoft's GraphRAG was built for these: it
groups the graph into clusters of closely connected nodes (communities), has a model write a
summary of each cluster ahead of time, and answers from those summaries. This spike doesn't build
that. The graph route would fall back to counting edges, and plain search would see 8 random
careers.
