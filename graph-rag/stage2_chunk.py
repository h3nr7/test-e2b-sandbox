"""Stage 2: cut every article into chunks of at most 4,000 characters.

Reads `data/wiki/<member_id>.txt` (from stage 1) and `data/house.json`
(for the MP's name), and writes `data/chunks.jsonl`, one JSON object per
chunk: `{"id": "39:0", "member_id": 39, "name": "...", "text": "..."}`.
The file is rewritten whole on every run. Articles are cut at line breaks,
and everything from a References, External links, See also, Notes or
Further reading heading onwards is dropped. Both the graph extraction
(stage 3) and plain search (stage 5) use these same chunks.

    uv run stage2_chunk.py
"""

from __future__ import annotations

import json
import re

from common import CHUNKS_FILE, WIKI_DIR, fail, load_members

CHUNK_SIZE = 4000

# A heading line such as "== References ==" or "=== See also ===".
TAIL_HEADING = re.compile(r"^=+\s*(References|External links|See also|Notes|Further reading)\s*=+$", re.IGNORECASE)


def chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """Pack whole lines into chunks of at most `size` characters.

    A single line longer than `size` becomes a chunk on its own. Everything
    from a tail heading (References and the like) on is dropped, and blank
    chunks are skipped.
    """
    chunks: list[str] = []
    current: list[str] = []
    length = 0  # length of "\n".join(current)

    def flush() -> None:
        chunk = "\n".join(current).strip()
        if chunk:
            chunks.append(chunk)

    for line in text.splitlines():
        if TAIL_HEADING.match(line.strip()):
            break
        added = len(line) + (1 if current else 0)  # +1 for the line break that joins it
        if current and length + added > size:
            flush()
            current, length = [], 0
            added = len(line)
        current.append(line)
        length += added
    flush()
    return chunks


def main() -> None:
    # Every fetched article, in house.json order (the file name is the member ID).
    members = [m for m in load_members() if (WIKI_DIR / f"{m.id}.txt").exists()]
    if not members:
        fail("no articles in data/wiki/: run `uv run stage1_fetch.py` first")

    rows = []
    for member in members:
        text = (WIKI_DIR / f"{member.id}.txt").read_text()
        for n, chunk in enumerate(chunk_text(text, CHUNK_SIZE)):
            rows.append({"id": f"{member.id}:{n}", "member_id": member.id, "name": member.name, "text": chunk})

    CHUNKS_FILE.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    average = sum(len(r["text"]) for r in rows) / len(rows) if rows else 0
    print(f"{len(members)} articles -> {len(rows)} chunks in data/{CHUNKS_FILE.name}, average {average:.0f} characters")


if __name__ == "__main__":
    main()
