"""Answers questions about the House of Commons from the committed snapshot.

`data/house.json` is written by `refresh_data.py`. The chat tools use
`Knowledge` to look members up (`find`, `search`) and to state the seat totals
(`facts`). Everything here is offline: no network, no keys.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from progress import TITLES

DATA_PATH = Path(__file__).parent / "data" / "house.json"


class Member(BaseModel):
    id: int
    name: str
    party: str
    constituency: str
    gender: str | None
    born: date | None
    member_since: date | None
    wikipedia: str | None = None  # English Wikipedia article title, from Wikidata

    def age(self, today: date | None = None) -> int | None:
        """Whole years from the date of birth up to `today` (default: the real today)."""
        if self.born is None:
            return None
        today = today or date.today()
        # Subtract one if this year's birthday has not come yet.
        before_birthday = (today.month, today.day) < (self.born.month, self.born.day)
        return today.year - self.born.year - before_birthday


class PartyTotal(BaseModel):
    party: str
    seats: int


class House(BaseModel):
    snapshot: date
    commons_seats: int
    commons_parties: list[PartyTotal]
    lords_members: int
    lords_parties: list[PartyTotal]
    members: list[Member]


def _normalise(name: str) -> str:
    """'  Ms  Diane ABBOTT ' -> 'diane abbott': lower case, single spaces, no leading title."""
    words = re.sub(r"\s+", " ", name).strip().lower().split(" ")
    while words and words[0].rstrip(".") in TITLES:
        words.pop(0)
    return " ".join(words)


def _contains(value: str, wanted: str | None) -> bool:
    """Case-insensitive substring match; an empty or missing filter matches everything."""
    return not wanted or wanted.strip().lower() in value.lower()


class Knowledge:
    def __init__(self, house: House) -> None:
        self.house = house

    @classmethod
    def load(cls, path: Path = DATA_PATH) -> Knowledge:
        return cls(House.model_validate_json(path.read_text()))

    def facts(self) -> str:
        h = self.house
        lines = [f"Snapshot date: {h.snapshot.isoformat()}", "", f"House of Commons: {h.commons_seats} seats"]
        lines += [f"- {p.party}: {p.seats}" for p in h.commons_parties]
        lines += ["", f"House of Lords: {h.lords_members} members"]
        lines += [f"- {p.party}: {p.seats}" for p in h.lords_parties]
        return "\n".join(lines)

    def get(self, member_id: int) -> Member | None:
        """The member with this Parliament member ID, or None."""
        return next((m for m in self.house.members if m.id == member_id), None)

    def find(self, name: str) -> list[Member]:
        """An exact name match if there is one, else every member whose name contains `name`."""
        wanted = _normalise(name)
        if not wanted:
            return []
        exact = [m for m in self.house.members if _normalise(m.name) == wanted]
        # Exact first, so "Diane Abbott" is not also answered with every "Abbott".
        return exact or [m for m in self.house.members if wanted in _normalise(m.name)]

    def search(
        self,
        *,
        party: str | None = None,
        name: str | None = None,
        constituency: str | None = None,
        limit: int = 25,
    ) -> tuple[list[Member], int]:
        """Members matching every given filter: at most `limit` rows, and the total count."""
        name = _normalise(name) if name else None
        matches = [
            m
            for m in self.house.members
            if _contains(m.party, party) and _contains(m.name, name) and _contains(m.constituency, constituency)
        ]
        return matches[:limit], len(matches)
