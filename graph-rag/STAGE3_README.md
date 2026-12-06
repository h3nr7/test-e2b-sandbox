# Stage 3: extract facts with LLMGraphTransformer ([`stage3_extract.py`](stage3_extract.py))

[← Stage 2: chunk](STAGE2_README.md) · [Index](README.md) · [Stage 4: clean and load →](STAGE4_README.md)

```
uv run stage3_extract.py --limit 20     # the first 20 MPs
uv run stage3_extract.py                # all of them
```

## What it does

It sends each chunk to LangChain's `LLMGraphTransformer`, which asks the model (`gpt-5.4-mini`,
temperature 0) to return nodes and relationships. They are limited to four kinds of fact:

| Relationship | Target |
|---|---|
| `STUDIED_AT` | a place of study |
| `WORKED_AT` | an employer |
| `COUNCILLOR_ON` | a local council |
| `HELD_POST` | a post |

Each can carry a `start_year` and an `end_year`. The chunk is prefixed with
`Article subject: <MP name>`, and the instructions say to extract only facts about that MP. They
also say that `COUNCILLOR_ON` is only for local government, that select committees are posts,
and that honours are not posts.

The result is saved, unfiltered, as `data/extracted/<member_id>.json`. Up to 8 chunks are sent at
once. An MP's file is written only when all their chunks succeeded; a re-run retries only the
missing ones.

## Why

This is the step that turns text into a graph. It's the only stage where a model decides what the
facts are. Everything later trusts this output.

The output is saved raw on purpose, so you can see what the model got wrong before stage 4 cleans
it.

## Look at

`data/extracted/163.json` (Stephen Timms). Look at the `target` spellings and `target_type`. In
other MPs' files, look for relationships whose `source` is someone else, or whose target is a
constituency: stage 4 removes those.

## Cost

One model call per chunk: 1,386 calls for all 650 MPs, five to ten minutes. A run on 116 MPs took
about 96 seconds; three MPs take about 4 seconds.

## Result on the full run

5,883 raw relationships from 646 MPs (four articles gave none).

## What the model gets wrong

These are the kinds of error found in the real output. Stage 4 fixes the ones code can catch:

- **Facts about the wrong person:** a spouse, a predecessor or a rival.
- **Constituencies read as posts:** "MP for East Ham" becomes a post called East Ham.
- **`COUNCILLOR_ON` as a catch-all** for any body an MP belonged to: all-party groups, the Shadow
  Cabinet, select committees, even the Privy Council.
- **Title-cased names:** "Bbc Radio London", "University Of Edinburgh".
- **The same place spelt several ways:** "Oxford University" and "University of Oxford".

The errors code can't catch are the dangerous ones: facts that look right but aren't. Mary
Creagh's article says she was "the PPS to the Chief Secretary to the Treasury"; the model
extracted that she *held* the post of Chief Secretary to the Treasury. Once that edge is in the
graph, the chat in stage 6 reports it as confidently as a true one, because the chat never sees
the source text. See stage 7 for how this shows up in answers.

## `LLMGraphTransformer` is sunset: what to use instead

`langchain-experimental`, where this stage imports `LLMGraphTransformer` from, was sunset
upstream: the notice went up on 22 May 2026 and the repository was archived on 26 May. Version
0.4.2 still works and is pinned; this stage prints a deprecation warning.

The notice doesn't name a successor for graph transformers. It says experimental features are now
better written as "focused packages or example implementations". That leaves two practical
options.

### 1. The same class in a new package: `langchain-neo4j`

`LLMGraphTransformer` also ships in `langchain-neo4j`, and LangChain's own Memgraph integration
page imports it from there:

```python
from langchain_neo4j import LLMGraphTransformer   # instead of langchain_experimental.graph_transformers
```

- **The same parameters:** `allowed_nodes`, `allowed_relationships`, `strict_mode` (default
  `True`), `node_properties`, `relationship_properties`, `additional_instructions` and
  `ignore_tool_usage`, plus `convert_to_graph_documents()` and its async version.
- **No Neo4j needed.** The constructor takes only the model, so it works without a database, and
  Memgraph is unaffected.
- **The change:** in `pyproject.toml`, swap `langchain-experimental==0.4.2` for
  `langchain-neo4j`, and change the import in `stage3_extract.py`.

Not checked by running it: the reference page's own docstring example still imports from
`langchain_experimental`, which suggests the code was copied across unchanged. The extra
dependencies `langchain-neo4j` brings in weren't checked either.

### 2. Your own structured output

`LLMGraphTransformer` is essentially a prompt plus a structured-output schema built from the
allowed types. You can write that directly, in about 30 lines:

```python
class Fact(BaseModel):
    relationship: Literal["STUDIED_AT", "WORKED_AT", "COUNCILLOR_ON", "HELD_POST"]
    target: str
    start_year: str | None = None
    end_year: str | None = None
    evidence: str   # the exact sentence from the chunk that states this fact

class Facts(BaseModel):
    facts: list[Fact]

extractor = ChatOpenAI(model="gpt-5.4-mini", temperature=0).with_structured_output(Facts)
```

Compared with the transformer:

- **Less cleaning.** The source is always the article's MP, and a relationship outside the four
  types can't be produced, so two of stage 4's rules go away.
- **Years are part of the schema,** not optional "properties".
- **Every fact carries an `evidence` quote.** Stage 4 could restore spellings from it, the chat
  could cite the text behind a graph answer, and it's exactly what a fact-check needs (see Jev
  below).
- **The whole prompt is yours to read,** instead of LangChain's built-in prompt plus
  `additional_instructions`.

The cost: you write and test your own prompt, and lose the ready-made `GraphDocument` output.
That doesn't matter here, because stage 4 loads with its own Cypher.

**Which one.** Option 1 is the quick fix: it keeps the spike as it is, on a maintained package.
Option 2 teaches more, since it shows what the transformer was doing all along, and its
`evidence` field fixes the weakness stage 7 kept finding: graph answers with no link back to the
text.

## Could TypeSafe Jev do this stage?

Partly. This stage does two jobs at once:

1. **It names things.** It reads "she read PPE at St Hilda's College, Oxford" and writes out
   `St Hilda's College, Oxford` as a new node. That's generating text.
2. **It judges how they connect.** It decides this is `STUDIED_AT`, not `WORKED_AT`, and that it's
   about the MP, not their spouse.

Jev, TypeSafe's System One model, answers typed questions with calibrated probabilities: a Choice
among options, a Noul (the probability that a statement is true), a Score or a Box. It never
writes text, so it can't do job 1 on its own. It's well suited to job 2, which is where most of
this stage's errors come from.

There are three ways to use it.

**A. The LLM proposes, Jev checks (the best fit).** Keep the extraction as it is, then send each
chunk to Jev once, with one Noul per extracted edge:

```
state:     { mp: "Mary Creagh", chunk: "<the chunk text>" }
question:  Noul  "Does `chunk` say that Mary Creagh held the post of Chief Secretary to the Treasury?"
           true:  the chunk says she held this post herself
           false: the chunk says she worked for or assisted the person who held it, e.g. as a PPS or adviser
```

Code keeps edges above 0.7, drops those below 0.3, and flags the ones in between. This catches
the errors stage 4's rules can't, such as Mary Creagh's post.

**B. Code proposes, Jev selects (no LLM at all).** Code finds candidate names in the chunk: an
entity tagger such as spaCy, plus patterns like "Secretary of State for …" and "… Council". For
each candidate, Jev answers a Noul ("Does `chunk` say Mary Creagh had a role at or with X?") and
a Choice (studied at, worked at, councillor on, or held post). TypeSafe calls this "select instead
of generate". The weak point moves to finding candidates: long post titles and unusual employer
names are easy for a tagger to miss, so recall would probably be worse than the LLM's.

**C. Replace stage 4's word rules.** One Choice per target: "What kind of thing is X?", with the
options university or school, employer, local council, government post, constituency, or other
body. Code decides what to keep. That removes the "must contain council or borough" rule, which
wrongly drops "Islington" and would wrongly keep a name like "Council of Europe".

**What it would fix.** Stage 7's biggest finding is that the graph is confidently wrong: an
extraction error comes back as a clean list. With A, every edge carries a probability
(`r.p = 0.94`), so the chat can filter on it (`WHERE r.p > 0.9`) or say which names in a list rest
on weak evidence. Option 2 above makes this easier still: the `evidence` quote is the natural
state for each question.

**Cost.** The 1,386 chunks are about 4 million characters, roughly 1 million tokens. Each chunk is
sent once with all its questions, and Jev's listed price is $0.042 per million input tokens with
output free, so checking the whole graph would cost cents. The question text adds a little on
top. This is an estimate, not a run.

**To try it,** A would be a new stage between 3 and 4 that adds a probability to every edge. It
needs a `TYPESAFE_API_KEY`. The data sent would be public Wikipedia text and MP names.

## Sources

- [Sunsetting `langchain-experimental` (issue #87)](https://github.com/langchain-ai/langchain-experimental/issues/87)
- [`LLMGraphTransformer` in `langchain-neo4j` (API reference)](https://reference.langchain.com/python/langchain-neo4j/graph_transformers/llm/LLMGraphTransformer)
- [Memgraph integrations, LangChain docs](https://docs.langchain.com/oss/python/integrations/providers/memgraph)
- [TypeSafe documentation](https://docs.typesafe.ai/llms.txt)
