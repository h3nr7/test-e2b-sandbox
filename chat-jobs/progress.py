"""The research Job model, and the progress.md file each member's folder holds.

`Progress` rewrites a member's progress.md every time the job changes. The
readers (`read_progress`, `list_progress`, `reset_stale`) work from the files on
disk only, so they also see folders left behind by an earlier run.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

OUTPUTS_DIR = Path(__file__).parent / "outputs"
PROGRESS_FILE = "progress.md"
TITLE_PREFIX = "# Research progress: "
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
TITLES = {"mr", "mrs", "ms", "miss", "dr", "sir", "dame"}

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


class Job(BaseModel):
    id: int
    member_id: int
    member: str
    slug: str
    status: JobStatus = "queued"
    position: int | None = None
    queued_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    turn: int = 0
    max_turns: int = 20
    sandbox_id: str | None = None
    steps: list[str] = []
    files: list[str] = []
    summary: str = ""
    error: str | None = None


def slugify(name: str) -> str:
    """'Ms Diane Abbott' -> 'diane-abbott'. Leading titles are dropped."""
    words = re.findall(r"[a-z0-9]+", name.lower())
    while words and words[0] in TITLES:
        words.pop(0)
    return "-".join(words)


def member_dir(slug: str, root: Path = OUTPUTS_DIR) -> Path:
    return root / slug


def _when(value: datetime | None) -> str:
    return value.strftime(TIME_FORMAT) if value else "-"


def _write_atomic(path: Path, text: str) -> None:
    """Write to a temporary file, then swap it in, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".progress-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


class Progress:
    """Keeps one job's progress.md in step with the job. Safe to call from two threads."""

    def __init__(self, job: Job, root: Path = OUTPUTS_DIR) -> None:
        self.job = job
        self.path = member_dir(job.slug, root) / PROGRESS_FILE
        self._lock = threading.Lock()

    def update(self, **fields) -> None:
        with self._lock:
            for name, value in fields.items():
                setattr(self.job, name, value)
            self._write()

    def step(self, note: str, result: str = "") -> None:
        with self._lock:
            line = f"{datetime.now():%H:%M:%S} {note}" + (f" ({result})" if result else "")
            self.job.steps.append(line)
            self._write()

    def render(self) -> str:
        job = self.job
        status = job.status + (f" (position {job.position})" if job.status == "queued" and job.position else "")
        lines = [
            f"{TITLE_PREFIX}{job.member}",
            "",
            f"- Job: {job.id}",
            f"- Status: {status}",
            f"- Queued: {_when(job.queued_at)}",
            f"- Started: {_when(job.started_at)}",
            f"- Updated: {_when(datetime.now())}",
            f"- Turn: {job.turn} of {job.max_turns}",
            f"- Sandbox: {job.sandbox_id or '-'}",
        ]
        if job.error:
            lines.append(f"- Error: {job.error}")
        lines += ["", "## Steps", ""]
        lines += [f"{n}. {s}" for n, s in enumerate(job.steps, 1)] or ["(none yet)"]
        lines += ["", "## Files", ""]
        lines += [f"- {f}" for f in job.files] or ["(none yet)"]
        lines += ["", "## Summary", "", job.summary or "(written when the job ends)"]
        return "\n".join(lines) + "\n"

    def _write(self) -> None:
        _write_atomic(self.path, self.render())


# --- Readers: from the files on disk only -------------------------------------


def read_progress(slug: str, root: Path = OUTPUTS_DIR) -> str | None:
    path = member_dir(slug, root) / PROGRESS_FILE
    return path.read_text() if path.is_file() else None


def _field(text: str, name: str) -> str:
    match = re.search(rf"^- {name}: (.*)$", text, flags=re.M)
    return match.group(1).strip() if match else "?"


def _progress_files(root: Path) -> list[Path]:
    return sorted(root.glob(f"*/{PROGRESS_FILE}")) if root.is_dir() else []


def list_progress(root: Path = OUTPUTS_DIR) -> list[str]:
    """One line per member folder with a progress.md: name, status, updated time."""
    lines = []
    for path in _progress_files(root):
        text = path.read_text()
        first = text.splitlines()[0] if text else ""
        name = first.removeprefix(TITLE_PREFIX) if first.startswith(TITLE_PREFIX) else path.parent.name
        lines.append(f"{name}: {_field(text, 'Status')}, updated {_field(text, 'Updated')}")
    return lines


def reset_stale(root: Path = OUTPUTS_DIR) -> list[str]:
    """Mark progress.md files left queued or running (by an earlier run) as cancelled."""
    changed = []
    for path in _progress_files(root):
        text = path.read_text()
        if _field(text, "Status").split(" ")[0] not in ("queued", "running"):
            continue
        text = re.sub(r"^- Status: .*$", "- Status: cancelled", text, count=1, flags=re.M)
        text = re.sub(r"^- Updated: .*$", f"- Updated: {_when(datetime.now())}", text, count=1, flags=re.M)
        _write_atomic(path, text)
        changed.append(path.parent.name)
    return changed
