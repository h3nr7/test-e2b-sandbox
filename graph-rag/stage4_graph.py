"""Stage 4: clean the extracted relationships and load the whole graph into Memgraph.

Reads `data/extracted/<member_id>.json` (from stage 3) and `data/house.json`,
and writes `data/graph.json`: the cleaned edges and a count for every
cleaning rule. Then it EMPTIES the Memgraph database at MEMGRAPH_URL and
loads the 650 MPs with their parties and constituencies, and the cleaned
edges. `--no-load` stops after `graph.json`.

The cleaning rules, in order:
  1. drop a relationship whose source is not the article's MP;
  2. drop any type other than the four, and take the label from the type;
  3. drop a HELD_POST or COUNCILLOR_ON whose target is a constituency
     ("MP for East Ham");
  4. drop a COUNCILLOR_ON whose target is not a council ("House of
     Commons", "Privy Council", a select committee);
  5. restore each target's spelling from its chunk's text ("Bbc" -> "BBC"),
     when `data/chunks.jsonl` (stage 2) is there and the text holds it;
  6. merge spellings of one name (case, punctuation, spaces, a leading
     "the", and the short ALIASES table);
  7. reduce years to their first four digits, else null;
  8. drop duplicates (same MP, type, target and years).

    uv run stage4_graph.py [--no-load]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from common import CHUNKS_FILE, EXTRACTED_DIR, GRAPH_FILE, Member, connect_graph, fail, load_members, load_settings

# The four extracted relationship types and the label of the node each points at.
LABEL_FOR_TYPE = {
    "STUDIED_AT": "PlaceOfStudy",
    "WORKED_AT": "Employer",
    "COUNCILLOR_ON": "Council",
    "HELD_POST": "Post",
}
LABELS = ["MP", "Party", "Constituency", *LABEL_FOR_TYPE.values()]

# Hand-written merges: a name key -> the display name it becomes. Keep it short.
# The display name also wins over other spellings of itself ("the University of Oxford").
ALIASES = {
    "oxford university": "University of Oxford",
    "oxford": "University of Oxford",
    "cambridge university": "University of Cambridge",
    "cambridge": "University of Cambridge",
    "lincoln college at the university of oxford": "Lincoln College, Oxford",
    "lse": "London School of Economics",
    "london school of economics and political science": "London School of Economics",
    "ucl": "University College London",
    "kcl": "King's College London",
    "british broadcasting corporation": "BBC",
    "treasury": "HM Treasury",
    "department for health": "Department of Health",
    "department for health and social care": "Department of Health and Social Care",
    "department for health social care": "Department of Health and Social Care",  # "&" is dropped from keys
}

TITLE = re.compile(r"^(sir|dame|dr|mr|mrs|ms|lord) ")  # applied to a name key
MP_FOR = re.compile(r"^(member of parliament|mp)( for .*)?$")  # applied to a name key
YEAR = re.compile(r"\d{4}")


def name_key(name: str) -> str:
    """The key two spellings must share to be one node: casefolded, no leading "the", no punctuation."""
    key = re.sub(r"[^\w\s]", "", name.casefold())
    key = " ".join(key.split())
    return key.removeprefix("the ")


def person_key(name: str) -> str:
    """A person's name key without a leading title, so "Sir Roger Gale" matches "Roger Gale"."""
    return TITLE.sub("", name_key(name))


CANONICAL = {name_key(name): name for name in ALIASES.values()}  # a merged node's key -> its display name


def year(value) -> str | None:
    """The first run of four digits ("June 2010" -> "2010"), else None."""
    match = YEAR.search(str(value)) if value is not None else None
    return match.group() if match else None


def is_seat(type_: str, target: str, constituencies: set[str]) -> bool:
    """True for a post or council that is really a seat in the Commons (rule 3)."""
    if type_ not in ("HELD_POST", "COUNCILLOR_ON"):
        return False
    key = name_key(target)
    return key in constituencies or bool(MP_FOR.match(key)) or any(key.endswith(f" for {c}") for c in constituencies)


def is_not_council(type_: str, target: str) -> bool:
    """True for a COUNCILLOR_ON whose target is not a local council (rule 4).

    A council is named as one: it has the word "council" or "borough"
    ("London Borough of Newham"), and is not the Privy Council.
    """
    key = name_key(target)
    named_as_council = bool({"council", "borough"} & set(key.split()))
    return type_ == "COUNCILLOR_ON" and (not named_as_council or "privy council" in key)


def text_spelling(target: str, text: str | None) -> str:
    """The target as the text spells it, found ignoring case; else the target unchanged (rule 5).

    Only a whole name counts ("Ford", not the end of "Oxford"); of several, the
    first that starts with a capital or a digit, else the first.
    """
    pattern = rf"(?<!\w){re.escape(target)}(?!\w)"
    found = [m.group() for m in re.finditer(pattern, text or "", re.IGNORECASE)]
    return next((s for s in found if s[0].isupper() or s[0].isdigit()), found[0] if found else target)


def clean(records: list[dict], members: list[Member], chunk_texts: dict[str, str] | None = None) -> dict:
    """Apply the cleaning rules to the raw stage 3 records; return the `graph.json` content.

    `chunk_texts` maps a chunk id to its text, for restoring spellings; without
    it the targets keep the transformer's spelling.
    """
    names = {m.id: person_key(m.name) for m in members}
    constituencies = {name_key(m.constituency) for m in members}
    stats = Counter(raw=0, kept=0, dropped_other_source=0, dropped_other_type=0,
                    dropped_constituency_post=0, dropped_not_council=0, dropped_duplicate=0, merged_names=0)
    chunk_texts = chunk_texts or {}

    # Rules 1 to 5: filter the raw relationships, then take each target's spelling from its text.
    kept = []
    for record in records:
        mp = record["member_id"]
        for rel in record["relationships"]:
            stats["raw"] += 1
            type_ = str(rel.get("type") or "").strip().upper()
            target = str(rel.get("target") or "").strip()
            if person_key(str(rel.get("source") or "")) != names.get(mp):
                stats["dropped_other_source"] += 1
            elif type_ not in LABEL_FOR_TYPE or not name_key(target):
                stats["dropped_other_type"] += 1  # an unknown type, or no target at all
            elif is_seat(type_, target, constituencies):
                stats["dropped_constituency_post"] += 1
            elif is_not_council(type_, target):
                stats["dropped_not_council"] += 1
            else:
                target = text_spelling(target, chunk_texts.get(rel.get("chunk")))
                kept.append({"mp": mp, "type": type_, "label": LABEL_FOR_TYPE[type_], "target": target,
                             "start_year": rel.get("start_year"), "end_year": rel.get("end_year"),
                             "source": rel.get("chunk")})

    # Rule 6: one node per (label, key); its name is the alias, else the most frequent spelling.
    def node(edge: dict) -> tuple[str, str]:
        key = name_key(edge["target"])
        return edge["label"], name_key(ALIASES.get(key, key))

    spellings: dict[tuple[str, str], Counter] = {}
    for edge in kept:
        spellings.setdefault(node(edge), Counter())[edge["target"]] += 1
    display = {}
    for (label, key), counts in spellings.items():
        display[label, key] = CANONICAL.get(key) or counts.most_common(1)[0][0]
        stats["merged_names"] += sum(1 for spelling in counts if spelling != display[label, key])

    # Rules 7 and 8: years, then duplicates.
    edges, seen = [], set()
    for edge in kept:
        edge["target"] = display[node(edge)]
        edge["start_year"], edge["end_year"] = year(edge["start_year"]), year(edge["end_year"])
        identity = (edge["mp"], edge["type"], node(edge), edge["start_year"], edge["end_year"])
        if identity in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(identity)
        edges.append(edge)
    stats["kept"] = len(edges)
    return {"edges": edges, "stats": dict(stats)}


def load(graph, members: list[Member], edges: list[dict]) -> dict:
    """Empty Memgraph, load the MPs and the cleaned edges, and return the counts read back.

    `graph` is a `MemgraphLangChain` (anything with `query(cypher, params)`).
    Labels and types in the query text come only from the fixed lists above;
    every value is a parameter.
    """
    graph.query("MATCH (n) DETACH DELETE n")
    graph.query("CREATE INDEX ON :MP(id)")  # creating an index that exists is a no-op in Memgraph
    for label in LABELS:
        graph.query(f"CREATE INDEX ON :{label}(name)")

    # Memgraph refuses a null inside a CREATE {...} map here, so values that can be
    # null are SET afterwards: setting null simply leaves the property absent.
    mps = [m.model_dump(include={"id", "name", "gender", "born", "member_since", "party", "constituency"})
           for m in members]
    graph.query(
        "UNWIND $rows AS row "
        "CREATE (m:MP {id: row.id, name: row.name}) "
        "SET m.gender = row.gender, m.born = row.born, m.member_since = row.member_since "
        "MERGE (p:Party {name: row.party}) "
        "MERGE (c:Constituency {name: row.constituency}) "
        "CREATE (m)-[:MEMBER_OF]->(p) "
        "CREATE (m)-[:REPRESENTS]->(c)",
        {"rows": mps},
    )
    print(f"loaded {len(mps)} MPs", flush=True)

    for type_, label in LABEL_FOR_TYPE.items():
        rows = [{key: e[key] for key in ("mp", "target", "start_year", "end_year", "source")}
                for e in edges if e["type"] == type_]
        if not rows:
            continue
        graph.query(
            "UNWIND $rows AS row "
            "MATCH (m:MP {id: row.mp}) "
            f"MERGE (t:{label} {{name: row.target}}) "
            f"CREATE (m)-[r:{type_} {{source: row.source}}]->(t) "
            "SET r.start_year = row.start_year, r.end_year = row.end_year",
            {"rows": rows},
        )
        print(f"loaded {len(rows)} {type_} edges", flush=True)
    return counts(graph)


def counts(graph) -> dict:
    """Nodes per label and edges per type, as Memgraph has them."""
    nodes = graph.query("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count ORDER BY label")
    rels = graph.query("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type")
    return {"nodes": {r["label"]: r["count"] for r in nodes}, "edges": {r["type"]: r["count"] for r in rels}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-load", action="store_true", help="write data/graph.json only; leave Memgraph alone")
    args = parser.parse_args(argv)

    files = sorted(EXTRACTED_DIR.glob("*.json"), key=lambda p: int(p.stem)) if EXTRACTED_DIR.is_dir() else []
    if not files:
        fail("no files in data/extracted/: run `uv run stage3_extract.py` first")
    records = [json.loads(path.read_text()) for path in files]
    members = load_members()
    chunk_texts = {}  # optional: without chunks.jsonl the transformer's spellings are kept
    if CHUNKS_FILE.exists():
        with CHUNKS_FILE.open() as f:
            rows = [json.loads(line) for line in f if line.strip()]
        chunk_texts = {row["id"]: row["text"] for row in rows}

    result = clean(records, members, chunk_texts)
    GRAPH_FILE.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    stats = result["stats"]
    print(f"{len(records)} members, {stats['raw']} raw relationships -> kept {stats['kept']} in data/{GRAPH_FILE.name}",
          flush=True)
    print("  " + ", ".join(f"{name} {n}" for name, n in stats.items() if name not in ("raw", "kept")), flush=True)
    if not chunk_texts:
        print(f"  no data/{CHUNKS_FILE.name}: names keep the transformer's spelling", flush=True)
    if args.no_load:
        return

    graph = connect_graph(load_settings(need_openai=False))
    found = load(graph, members, result["edges"])
    print("nodes: " + ", ".join(f"{label} {n}" for label, n in found["nodes"].items()), flush=True)
    print("edges: " + ", ".join(f"{type_} {n}" for type_, n in found["edges"].items()), flush=True)


if __name__ == "__main__":
    main()
