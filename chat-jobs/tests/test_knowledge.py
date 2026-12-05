"""Tests for knowledge.py. Offline: they read the committed data/house.json."""

from datetime import date

import pytest

from knowledge import DATA_PATH, Knowledge, Member
from progress import TITLES


@pytest.fixture(scope="module")
def kb() -> Knowledge:
    return Knowledge.load()


def seats_for(kb: Knowledge, party: str) -> int:
    return next(p.seats for p in kb.house.commons_parties if p.party == party)


# --- The committed snapshot ---------------------------------------------------


def test_snapshot_has_650_members_and_commons_totals_add_up(kb):
    house = kb.house
    assert DATA_PATH.is_file()
    assert len(house.members) == 650
    assert house.commons_seats == 650
    assert sum(p.seats for p in house.commons_parties) == 650
    assert house.lords_members == sum(p.seats for p in house.lords_parties) > 0


def test_at_least_500_members_have_a_date_of_birth(kb):
    assert sum(1 for m in kb.house.members if m.born) >= 500


def test_names_are_stored_without_a_leading_title(kb):
    assert all(m.name.split()[0].lower() not in TITLES for m in kb.house.members)


# --- find ---------------------------------------------------------------------


@pytest.mark.parametrize("query", ["diane abbott", "Ms Diane Abbott", "  DIANE   ABBOTT "])
def test_find_exact_name_ignores_case_and_title(kb, query):
    found = kb.find(query)
    assert [m.name for m in found] == ["Diane Abbott"]


def test_find_partial_name_returns_every_match(kb):
    found = kb.find("smith")
    assert len(found) > 1
    assert all("smith" in m.name.lower() for m in found)


def test_find_no_match_returns_empty_list(kb):
    assert kb.find("zzzz") == []


# --- search -------------------------------------------------------------------


def test_search_by_party_matches_the_seat_count(kb):
    rows, total = kb.search(party="green")
    assert rows and all(m.party == "Green Party" for m in rows)
    assert total == seats_for(kb, "Green Party")


def test_search_with_no_filter_returns_25_rows_of_650(kb):
    rows, total = kb.search(limit=25)
    assert len(rows) == 25
    assert total == 650


def test_search_filters_combine_with_and(kb):
    rows, total = kb.search(party="LABOUR", name="abbott")
    assert total == len(rows) >= 1
    assert all("labour" in m.party.lower() and "abbott" in m.name.lower() for m in rows)
    assert kb.search(party="green", name="diane abbott") == ([], 0)


def test_search_by_constituency(kb):
    rows, total = kb.search(constituency="hackney north")
    assert total == 1 and rows[0].name == "Diane Abbott"


# --- age ----------------------------------------------------------------------


def make_member(born: date | None) -> Member:
    return Member(id=1, name="Test Member", party="Test", constituency="Test", gender=None, born=born, member_since=None)


def test_age_counts_whole_years():
    member = make_member(date(1980, 6, 15))
    assert member.age(date(2026, 6, 14)) == 45
    assert member.age(date(2026, 6, 15)) == 46


def test_age_is_none_without_a_date_of_birth():
    assert make_member(None).age(date(2026, 6, 15)) is None


# --- facts --------------------------------------------------------------------


def test_get_finds_a_member_by_parliament_id(kb):
    assert kb.get(172).name == "Diane Abbott"
    assert kb.get(999_999) is None


def test_namesakes_have_their_own_wikipedia_title(kb):
    # The bare name "Paul Davies" is a physicist's page; the MP has his own.
    davies = kb.get(5317)
    assert (davies.name, davies.constituency) == ("Paul Davies", "Colne Valley")
    assert davies.wikipedia == "Paul Davies (Labour politician)"
    assert sum(1 for m in kb.house.members if m.wikipedia) >= 500


def test_wikipedia_defaults_to_none():
    assert make_member(None).wikipedia is None


def test_facts_lists_snapshot_date_totals_and_every_party(kb):
    text = kb.facts()
    assert kb.house.snapshot.isoformat() in text
    assert "650" in text
    for party in kb.house.commons_parties:
        assert f"{party.party}: {party.seats}" in text
    assert str(kb.house.lords_members) in text
