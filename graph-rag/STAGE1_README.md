# Stage 1: fetch the Wikipedia articles ([`stage1_fetch.py`](stage1_fetch.py))

[Index](README.md) · [Stage 2: chunk →](STAGE2_README.md)

```
uv run stage1_fetch.py --limit 20     # the first 20 MPs
uv run stage1_fetch.py                # all 650
```

## What it does

For each MP in `data/house.json`, it asks Wikipedia's API for the article as plain text and saves
it as `data/wiki/<member_id>.txt`. The article title comes from the `wikipedia` field in
`house.json`, which was matched on the Parliament member ID, so an MP who shares a name with
someone else gets their own page.

It skips MPs whose file already exists, so you can stop it and run it again. `--force` fetches
again. After that, run stage 3 with `--force` too, because its saved files point at the old
chunks.

## Why

The graph needs text to extract facts from. `house.json` only has each MP's party, constituency,
gender and dates. The articles have their education, jobs, council seats and posts.

## Look at

`data/wiki/39.txt`: John Whittingdale, the first MP in `house.json`.

## Cost

No model calls. Wikipedia allows about 10 requests a minute from a client that gives no contact
details, so the stage waits 6.2 s between requests. That's about 10 pages a minute, or a bit over
an hour for all 650.

Set `WIKI_CONTACT` in `.env` (an email or URL) and it waits 0.5 s instead: Wikipedia lets
identified clients go faster. Nothing is sent to Wikipedia about you unless you set it yourself;
without it the User-Agent is `graph-rag-spike/0.1 (learning project)`.

When Wikipedia answers HTTP 429 (too many requests), the stage waits as told and tries again, up
to 6 times.

## Result on the full run

650 articles, none missing. Four of them (Bambos Charalambous, Chris Hazzard, Chris Kane, Katrina
Murray) later gave no facts in stage 3.
