"""Stage 1: fetch each MP's Wikipedia article as plain text.

Reads `data/house.json` (each MP's `wikipedia` title) and writes
`data/wiki/<member_id>.txt`, the article text and nothing else. Uses
Wikipedia's extracts API with the standard library only, one request at a
time: 6.2 s apart (Wikipedia's limit for a client without contact details),
or 0.5 s apart when `WIKI_CONTACT` is set and added to the User-Agent. On
HTTP 429 it waits as told and tries again. Members whose file exists are
skipped, so a re-run only fetches what is missing.

    uv run stage1_fetch.py [--limit N] [--force]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from common import WIKI_DIR, fail, load_members, load_settings

API_URL = "https://en.wikipedia.org/w/api.php"
SLOW_PAUSE = 6.2  # seconds between requests without contact details (10 a minute)
FAST_PAUSE = 0.5  # with WIKI_CONTACT set
MAX_TRIES = 6  # attempts per article when Wikipedia answers 429
DEFAULT_WAIT = 10  # seconds to wait on 429 without a Retry-After header
MAX_WAIT = 90  # never wait longer than this on one 429


def user_agent(contact: str | None) -> str:
    """The User-Agent; contact details appear only if you set WIKI_CONTACT."""
    if contact:
        return f"graph-rag-spike/0.1 (learning project; {contact})"
    return "graph-rag-spike/0.1 (learning project)"


def retry_wait(err: urllib.error.HTTPError) -> float:
    """Seconds to wait after a 429: Retry-After if given, else 10, at most 90."""
    try:
        wait = float(err.headers.get("Retry-After"))
    except (TypeError, ValueError):
        wait = DEFAULT_WAIT
    return min(wait, MAX_WAIT)


def fetch_article(title: str, user_agent: str) -> str | None:
    """The article's plain text, or None if the page is missing or has no text.

    Waits and retries on HTTP 429 (up to 6 tries); any other HTTP error, or a
    seventh 429, is raised.
    """
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
        "titles": title,
    }
    request = urllib.request.Request(f"{API_URL}?{urllib.parse.urlencode(params)}", headers={"User-Agent": user_agent})
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read())
            break
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == MAX_TRIES:
                raise
            time.sleep(retry_wait(err))
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    text = pages[0].get("extract", "").strip()
    return text or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch each MP's Wikipedia article into data/wiki/.")
    parser.add_argument("--limit", type=int, help="only the first N members in house.json")
    parser.add_argument("--force", action="store_true", help="fetch again even if the file exists")
    args = parser.parse_args()

    settings = load_settings(need_openai=False)
    agent = user_agent(settings.wiki_contact)
    pause = FAST_PAUSE if settings.wiki_contact else SLOW_PAUSE
    members = load_members(args.limit)
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    print(f"fetching up to {len(members)} articles, {pause} s apart", flush=True)

    fetched = skipped = missing = 0
    requested = False  # pause only between requests, not before the first
    for i, member in enumerate(members, start=1):
        path = WIKI_DIR / f"{member.id}.txt"
        if path.exists() and not args.force:
            skipped += 1
        elif not member.wikipedia:
            print(f"[missing] {member.name}: no Wikipedia title in house.json", flush=True)
            missing += 1
        else:
            if requested:
                time.sleep(pause)
            requested = True
            try:
                text = fetch_article(member.wikipedia, agent)
            except urllib.error.URLError as err:
                fail(f"Wikipedia request failed for {member.wikipedia!r}: {err}")
            if text is None:
                print(f"[missing] {member.name}: no text for {member.wikipedia!r}", flush=True)
                missing += 1
            else:
                path.write_text(text)
                fetched += 1
        if i % 25 == 0:
            print(f"  {i}/{len(members)} members: fetched {fetched}, skipped {skipped}, missing {missing}", flush=True)

    note = " (nothing new to fetch: all already in data/wiki/)" if skipped == len(members) else ""
    print(f"fetched {fetched}, skipped {skipped}, missing {missing}{note}", flush=True)


if __name__ == "__main__":
    main()
