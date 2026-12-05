"""Build data/house.json: a snapshot of the House of Commons for the chat agent.

Run it from chat-jobs/ with `uv run refresh_data.py`. It uses the standard
library only and needs no API key. Three public sources:

- UK Parliament Members API: every current MP (20 per page, the maximum).
- UK Parliament Members API: seats by party for the Commons and the Lords.
- Wikidata SPARQL: dates of birth and English Wikipedia article titles,
  matched on the Parliament member ID (P10428), so an MP who shares a name
  with someone else still gets their own article.

The file it writes is what `knowledge.Knowledge.load()` reads.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from progress import TITLES

DATA_PATH = Path(__file__).parent / "data" / "house.json"
MEMBERS_API = "https://members-api.parliament.uk/api"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
WIKIDATA_QUERY = """SELECT ?id ?dob ?article WHERE {
  ?p wdt:P10428 ?id .
  OPTIONAL { ?p wdt:P569 ?dob }
  OPTIONAL { ?article schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> }
}"""
WIKI_PREFIX = "https://en.wikipedia.org/wiki/"
# Wikidata asks automated clients to identify themselves.
USER_AGENT = "chat-jobs-learning-demo/0.1 (refresh_data.py; Python urllib)"
PAGE_SIZE = 20
RETRY_WAIT = 5  # seconds before the one retry


def fetch_json(url: str, accept: str = "application/json", timeout: int = 60) -> dict:
    """GET a URL and parse JSON. Retries once after a short wait, then raises."""
    request = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": USER_AGENT})
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except (OSError, json.JSONDecodeError) as error:  # URLError and timeouts are OSErrors
            if attempt == 2:
                raise RuntimeError(f"{url[:100]}... failed twice: {error}") from error
            print(f"  request failed ({error}); retrying in {RETRY_WAIT}s", file=sys.stderr)
            time.sleep(RETRY_WAIT)
    raise AssertionError("unreachable")


def strip_title(name: str) -> str:
    """'Ms Diane Abbott' -> 'Diane Abbott'. Same titles as progress.slugify drops."""
    words = name.split()
    while words and words[0].lower().rstrip(".") in TITLES:
        words.pop(0)
    return " ".join(words)


def fetch_members() -> list[dict]:
    members, skip, total = [], 0, None
    while total is None or skip < total:
        url = f"{MEMBERS_API}/Members/Search?House=1&IsCurrentMember=true&skip={skip}&take={PAGE_SIZE}"
        page = fetch_json(url)
        total = page["totalResults"]
        for item in page["items"]:
            members.append(item["value"])
        skip += PAGE_SIZE
    return members


def fetch_parties(house: int, today: date) -> list[dict]:
    page = fetch_json(f"{MEMBERS_API}/Parties/StateOfTheParties/{house}/{today.isoformat()}")
    parties = [{"party": i["value"]["party"]["name"], "seats": i["value"]["total"]} for i in page["items"]]
    return sorted(parties, key=lambda p: (-p["seats"], p["party"]))


def fetch_wikidata() -> tuple[dict[int, str], dict[int, str]]:
    """Parliament member ID -> date of birth, and -> English Wikipedia title."""
    url = f"{WIKIDATA_SPARQL}?{urllib.parse.urlencode({'query': WIKIDATA_QUERY})}"
    rows = fetch_json(url, accept="application/sparql-results+json", timeout=120)["results"]["bindings"]
    return parse_wikidata(rows)


def parse_wikidata(rows: list[dict]) -> tuple[dict[int, str], dict[int, str]]:
    births: dict[int, str] = {}
    titles: dict[int, str] = {}
    for row in rows:
        try:
            member_id = int(row["id"]["value"])
        except ValueError:
            continue
        if "dob" in row:
            born = row["dob"]["value"][:10]  # "1953-09-27T00:00:00Z" -> "1953-09-27"
            # A person can have several date-of-birth statements; keep the earliest
            # so every run picks the same one.
            if member_id not in births or born < births[member_id]:
                births[member_id] = born
        if "article" in row:
            # ".../wiki/Paul_Davies_(Labour_politician)" -> "Paul Davies (Labour politician)"
            path = row["article"]["value"].removeprefix(WIKI_PREFIX)
            title = urllib.parse.unquote(path).replace("_", " ")
            if member_id not in titles or title < titles[member_id]:  # same pick every run
                titles[member_id] = title
    return births, titles


def member_row(raw: dict, births: dict[int, str], titles: dict[int, str]) -> dict:
    membership = raw.get("latestHouseMembership") or {}
    start = membership.get("membershipStartDate")
    return {
        "id": raw["id"],
        "name": strip_title(raw["nameDisplayAs"]),
        "party": (raw.get("latestParty") or {}).get("name", ""),
        "constituency": membership.get("membershipFrom", ""),
        "gender": raw.get("gender"),
        "born": births.get(raw["id"]),
        "member_since": start[:10] if start else None,
        "wikipedia": titles.get(raw["id"]),
    }


def main() -> int:
    today = date.today()
    try:
        print("Fetching members...")
        raw_members = fetch_members()
        print("Fetching party totals...")
        commons = fetch_parties(1, today)
        lords = fetch_parties(2, today)
        print("Fetching dates of birth and Wikipedia titles from Wikidata...")
        births, titles = fetch_wikidata()
        if not births:
            raise RuntimeError("Wikidata returned no dates of birth")
    except RuntimeError as error:
        # Stop rather than write a snapshot with missing parts (e.g. no birth dates).
        print(f"Error: {error}\nNo file written.", file=sys.stderr)
        return 1

    members = sorted((member_row(m, births, titles) for m in raw_members), key=lambda m: m["id"])
    house = {
        "snapshot": today.isoformat(),
        "commons_seats": sum(p["seats"] for p in commons),
        "commons_parties": commons,
        "lords_members": sum(p["seats"] for p in lords),
        "lords_parties": lords,
        "members": members,
    }
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps(house, indent=1, ensure_ascii=False) + "\n")
    with_dob = sum(1 for m in members if m["born"])
    print(f"Wrote {len(members)} members to data/{DATA_PATH.name}")
    with_wiki = sum(1 for m in members if m["wikipedia"])
    print(f"{with_dob} of {len(members)} have a date of birth")
    print(f"{with_wiki} of {len(members)} have a Wikipedia title")
    return 0


if __name__ == "__main__":
    sys.exit(main())
