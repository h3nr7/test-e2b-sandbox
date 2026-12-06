# Stage 2: cut the articles into chunks ([`stage2_chunk.py`](stage2_chunk.py))

[← Stage 1: fetch](STAGE1_README.md) · [Index](README.md) · [Stage 3: extract →](STAGE3_README.md)

```
uv run stage2_chunk.py
```

## What it does

It cuts each article at line breaks into chunks of at most 4,000 characters. It drops everything
from a "References", "External links", "See also", "Notes" or "Further reading" heading onwards.
It writes `data/chunks.jsonl`, one JSON object per chunk:

```json
{"id": "39:0", "member_id": 39, "name": "John Whittingdale", "text": "..."}
```

The id is `<member_id>:<chunk number>`.

## Why

A model reads a chunk better than a whole article, and plain search needs passages of a size it
can compare.

**This is the last stage both routes share.** The graph route sends these chunks to the model to
pull out facts (stage 3). The plain-search route turns the same chunks into embeddings (stage 5).
Because both start from the same text, the comparison in stage 7 is fair.

Every graph edge later records the id of the chunk it came from, so any fact can be traced back
to its text.

## Look at

```
head -c 1500 data/chunks.jsonl
```

## Cost

Under a second. All 650 articles made 1,386 chunks, about 2,900 characters each.
