"""Stage 3: turn chunks into raw relationships with LangChain's LLMGraphTransformer.

Reads `data/chunks.jsonl` (from stage 2) and `data/house.json`, and writes
`data/extracted/<member_id>.json` per MP:

    {"member_id": 163, "name": "Stephen Timms", "chunks": 3,
     "relationships": [{"source": "Stephen Timms", "type": "STUDIED_AT",
                        "target": "Emmanuel College, Cambridge", "target_type": "Placeofstudy",
                        "start_year": "1977", "end_year": "1978", "chunk": "163:0"}]}

The transformer is limited to four relationships (studied at, worked at,
councillor on, held post) with two year properties. Every relationship it
returns is saved as it came back, unfiltered: cleaning is stage 4's job, so
what it removes can be seen. One model call per chunk, at most 8 at once.
A member's file is written only when all its chunks succeeded; members whose
file exists are skipped, so a re-run retries only the ones that failed.

    uv run stage3_extract.py [--limit N] [--force]
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict

from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI

from common import EXTRACTED_DIR, load_members, load_settings, read_chunks

IN_FLIGHT = 8  # chunks sent to the model at once
PROGRESS_EVERY = 25  # members

ALLOWED_NODES = ["Person", "PlaceOfStudy", "Employer", "LocalCouncil", "Post"]
ALLOWED_RELATIONSHIPS = [
    ("Person", "STUDIED_AT", "PlaceOfStudy"),
    ("Person", "WORKED_AT", "Employer"),
    ("Person", "COUNCILLOR_ON", "LocalCouncil"),
    ("Person", "HELD_POST", "Post"),
]
INSTRUCTIONS = """\
Each text is part of a Wikipedia article about one UK Member of Parliament, \
named on its first line after "Article subject:". Extract only relationships \
whose source is that MP, and use exactly that name for the MP. Ignore facts \
about anyone else. A constituency is not a Post. COUNCILLOR_ON is only for an \
elected seat on a local government council, such as Leeds City Council or the \
London Borough of Newham; never use it for a parliamentary committee, the Privy \
Council, the Cabinet, the House of Commons or a constituency. A seat on a select \
committee is a HELD_POST. An honour, medal or award is not a Post. Being an \
MP, or a member of a political party, is not a job: do not record it as \
WORKED_AT or HELD_POST. Give start_year and end_year as four-digit years when \
the text states them; leave them out otherwise."""


def build_transformer(model: str) -> LLMGraphTransformer:
    """A transformer that only extracts the fixed set of relationships, with their years."""
    return LLMGraphTransformer(
        llm=ChatOpenAI(model=model, temperature=0),
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        relationship_properties=["start_year", "end_year"],
        additional_instructions=INSTRUCTIONS,
        strict_mode=True,  # drop anything outside the allowed nodes and relationships
    )


def to_document(chunk: dict) -> Document:
    """The text the model sees: the MP's name, then the chunk."""
    return Document(page_content=f"Article subject: {chunk['name']}\n\n{chunk['text']}")


def to_record(member_id: int, name: str, graph_documents: list, chunk_ids: list[str]) -> dict:
    """One MP's extracted file: every relationship, in chunk order, tagged with its chunk id."""
    relationships = []
    for chunk_id, graph_document in zip(chunk_ids, graph_documents, strict=True):
        for r in graph_document.relationships:
            properties = r.properties or {}
            relationships.append(
                {
                    "source": r.source.id,
                    "type": r.type,
                    "target": r.target.id,
                    "target_type": r.target.type,
                    "start_year": properties.get("start_year"),
                    "end_year": properties.get("end_year"),
                    "chunk": chunk_id,
                }
            )
    return {"member_id": member_id, "name": name, "chunks": len(chunk_ids), "relationships": relationships}


async def extract_member(transformer, member, chunks: list[dict], gate: asyncio.Semaphore) -> dict:
    """Run every chunk of one MP through the transformer and build its record; raises if any chunk fails."""

    async def one(chunk: dict):
        async with gate:  # one document per call, so the gate counts chunks
            [graph_document] = await transformer.aconvert_to_graph_documents([to_document(chunk)])
            return graph_document

    graph_documents = await asyncio.gather(*(one(c) for c in chunks))
    return to_record(member.id, member.name, graph_documents, [c["id"] for c in chunks])


async def extract_all(transformer, todo: list, chunks_by_member: dict) -> tuple[int, list[str]]:
    """Extract the members in `todo`, writing each file as it finishes; returns (relationships, failures)."""
    gate = asyncio.Semaphore(IN_FLIGHT)

    async def run(member):
        try:
            return member, await extract_member(transformer, member, chunks_by_member[member.id], gate), None
        except Exception as error:  # rate limit, bad response: report it and carry on with the rest
            first_line = (str(error).splitlines() or [""])[0][:200]
            return member, None, f"{type(error).__name__}: {first_line}"

    found, failures = 0, []
    tasks = [run(m) for m in todo]
    for finished, next_member in enumerate(asyncio.as_completed(tasks), start=1):
        member, record, error = await next_member
        if record is None:
            failures.append(f"{member.id} {member.name} ({error})")
        else:
            (EXTRACTED_DIR / f"{member.id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
            found += len(record["relationships"])
        if finished % PROGRESS_EVERY == 0:
            print(f"  {finished}/{len(todo)} members, {found} relationships so far", flush=True)
    return found, failures


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only the first N members (in house.json order) that have chunks")
    parser.add_argument("--force", action="store_true", help="redo members whose file already exists")
    args = parser.parse_args(argv)

    chunks_by_member: dict[int, list[dict]] = defaultdict(list)
    for chunk in read_chunks():  # stops with an error naming stage 2 if there are none
        chunks_by_member[chunk["member_id"]].append(chunk)
    members = [m for m in load_members() if m.id in chunks_by_member][: args.limit]

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    todo = [m for m in members if args.force or not (EXTRACTED_DIR / f"{m.id}.json").exists()]
    skipped = len(members) - len(todo)

    found, failures = 0, []
    if todo:  # no key and no model needed when everything is already done
        settings = load_settings()
        print(f"extracting {len(todo)} members with {settings.openai_model} ({skipped} already done)", flush=True)
        found, failures = asyncio.run(extract_all(build_transformer(settings.openai_model), todo, chunks_by_member))

    for failure in failures:
        print(f"[failed] {failure}", flush=True)
    done = len(todo) - len(failures)
    print(
        f"done {done}, skipped {skipped}, failed {len(failures)}, {found} relationships found in data/extracted/",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
