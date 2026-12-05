"""Offline tests for refresh_data.py's reading of the Wikidata answer (no network)."""

from refresh_data import parse_wikidata


def row(member_id: str, dob: str | None = None, article: str | None = None) -> dict:
    r = {"id": {"value": member_id}}
    if dob:
        r["dob"] = {"value": dob}
    if article:
        r["article"] = {"value": article}
    return r


def test_births_and_wikipedia_titles_by_member_id():
    rows = [
        row("5317", "1957-10-01T00:00:00Z", "https://en.wikipedia.org/wiki/Paul_Davies_(Labour_politician)"),
        row("172", "1953-09-27T00:00:00Z", "https://en.wikipedia.org/wiki/Diane_Abbott"),
        row("172", "1950-01-01T00:00:00Z"),  # a second date of birth: the earliest wins
        row("9", None, "https://en.wikipedia.org/wiki/S%C3%B8ren_Example"),  # no date of birth
        row("Q1", "1960-01-01T00:00:00Z"),  # not a number: skipped
    ]
    births, titles = parse_wikidata(rows)
    assert births == {5317: "1957-10-01", 172: "1950-01-01"}
    assert titles == {5317: "Paul Davies (Labour politician)", 172: "Diane Abbott", 9: "Søren Example"}
