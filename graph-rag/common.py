"""Shared helpers for every stage: paths, settings, the MPs, chunks and the graph connection.

Reads `data/house.json` (the 650 MPs, committed) and the repo root's `.env`
(keys, never printed). Writes nothing. Each stage imports what it needs from
here, so the file layout under `data/` is defined in one place.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, NoReturn

from dotenv import load_dotenv
from langchain_memgraph import MemgraphLangChain
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent  # the graph-rag/ folder
ENV_PATH = ROOT.parent / ".env"  # the repo root's .env

DATA = ROOT / "data"
HOUSE_FILE = DATA / "house.json"  # committed snapshot of the Commons
WIKI_DIR = DATA / "wiki"  # stage 1: <member_id>.txt
CHUNKS_FILE = DATA / "chunks.jsonl"  # stage 2
EXTRACTED_DIR = DATA / "extracted"  # stage 3: <member_id>.json
GRAPH_FILE = DATA / "graph.json"  # stage 4
INDEX_FILE = DATA / "index.npz"  # stage 5
COMPARE_FILE = DATA / "compare.md"  # stage 7

DEFAULT_MODEL = "gpt-5.4-mini"
EMBED_MODEL = "text-embedding-3-small"


def fail(message: str) -> NoReturn:
    """Print a one-line `[error] ...` and stop with exit code 1."""
    print(f"[error] {message}")
    raise SystemExit(1)


class Settings(BaseModel):
    """Configuration from the environment or the repo root's .env."""

    openai_api_key: Annotated[str, Field(repr=False)] = ""  # empty when a stage needs no model
    openai_model: str = DEFAULT_MODEL
    memgraph_url: str = "bolt://localhost:7687"
    wiki_contact: str | None = None  # added to the Wikipedia User-Agent only if you set it


def load_settings(need_openai: bool = True) -> Settings:
    """Load settings; with `need_openai`, stop when OPENAI_API_KEY is missing."""
    # override=False: variables already in the environment win; a missing file is fine.
    load_dotenv(ENV_PATH, override=False)
    env = {
        "openai_api_key": os.environ.get("OPENAI_API_KEY"),
        "openai_model": os.environ.get("OPENAI_MODEL"),
        "memgraph_url": os.environ.get("MEMGRAPH_URL"),
        "wiki_contact": os.environ.get("WIKI_CONTACT"),
    }
    settings = Settings(**{key: value for key, value in env.items() if value})  # unset or empty: default
    if need_openai and not settings.openai_api_key:
        fail("missing in the environment or .env: OPENAI_API_KEY")
    return settings


class Member(BaseModel):
    """One MP from `house.json`."""

    id: int  # Parliament member ID
    name: str
    party: str
    constituency: str
    gender: str | None
    born: str | None  # "YYYY-MM-DD"
    member_since: str | None  # "YYYY-MM-DD"
    wikipedia: str | None  # English Wikipedia article title


def load_members(limit: int | None = None) -> list[Member]:
    """The MPs in `house.json` order; only the first `limit` if given."""
    members = json.loads(HOUSE_FILE.read_text())["members"]
    return [Member.model_validate(m) for m in members[:limit]]


def read_chunks() -> list[dict]:
    """The rows of `chunks.jsonl`; stops with an error naming stage 2 if it is missing."""
    if not CHUNKS_FILE.exists():
        fail("no data/chunks.jsonl: run `uv run stage2_chunk.py` first")
    with CHUNKS_FILE.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def connect_graph(settings: Settings) -> MemgraphLangChain:
    """Connect to Memgraph and check it answers; stop with a hint if it does not."""
    try:
        graph = MemgraphLangChain(url=settings.memgraph_url, username="", password="")
        graph.query("RETURN 1")  # the constructor does not connect; this does
    except Exception:
        fail(f"Memgraph is not reachable at {settings.memgraph_url}: run `docker compose up -d` in graph-rag/")
    return graph


def require_loaded_graph(graph) -> None:
    """Stop with an error naming stage 4 if the graph holds no MPs (Memgraph is up but nothing was loaded)."""
    [row] = graph.query("MATCH (m:MP) RETURN count(m) AS mps")
    if not row["mps"]:
        fail("the graph is empty: run `uv run stage4_graph.py` first")
