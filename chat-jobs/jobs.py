"""The FIFO research queue: one worker thread runs jobs one at a time, in order.

`submit` only records a job and writes its progress.md, so the chat is never
blocked by a running job. At most `capacity` jobs (5) are outstanding, that
is queued or running, and a member can have only one of them at a time. The
work itself is done by a `runner` (the researcher, or a fake in tests):

- the runner returns: the job is done;
- the runner raises `Stopped`: the job is cancelled;
- the runner raises anything else: the job failed, with that text as error.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from agent import Stopped
from progress import OUTPUTS_DIR, Job, Progress, reset_stale, slugify

MAX_OUTSTANDING = 20

Runner = Callable[[Job, Progress], None]


class QueueFull(Exception):
    """Refused: `capacity` jobs are already queued or running."""


class AlreadyQueued(Exception):
    """Refused: this member already has a job queued or running."""


class JobQueue:
    def __init__(
        self,
        runner: Runner,
        *,
        root: Path = OUTPUTS_DIR,
        on_change: Callable[[Job], None] | None = None,
        capacity: int = MAX_OUTSTANDING,
    ) -> None:
        self._runner = runner
        self._root = root
        self._on_change = on_change
        self._capacity = capacity
        self._jobs: list[Job] = []
        self._progress: dict[int, Progress] = {}  # job id -> its progress.md writer
        self._stopped = False
        self._thread: threading.Thread | None = None
        # One condition guards all the state above. The worker sleeps on it
        # until there is a job; wait() sleeps on it until nothing is left.
        # The runner itself runs outside it, so submit() never waits on a job.
        self._cond = threading.Condition()

    def start(self) -> None:
        reset_stale(self._root)  # before any new job writes a progress.md
        self._thread = threading.Thread(target=self._work, name="job-worker", daemon=True)
        self._thread.start()

    def submit(self, member_id: int, member: str) -> Job:
        slug = slugify(member)
        with self._cond:
            # Every check comes before the first write, so a refusal leaves no trace.
            if self._stopped:
                raise RuntimeError("the job queue has stopped")
            if self._outstanding() >= self._capacity:
                raise QueueFull(f"queue is full ({self._capacity} jobs)")
            if any(j.slug == slug for j in self._jobs if j.status in ("queued", "running")):
                raise AlreadyQueued(f"{member} already has a research job queued or running")
            job = Job(
                id=len(self._jobs) + 1,
                member_id=member_id,
                member=member,
                slug=slug,
                position=len(self._waiting()) + 1,
                queued_at=datetime.now(),
            )
            self._jobs.append(job)
            self._progress[job.id] = progress = Progress(job, root=self._root)
            progress.update()  # overwrites any progress.md from an earlier job
            self._cond.notify_all()
            return job

    def jobs(self) -> list[Job]:
        with self._cond:
            return list(self._jobs)

    def outstanding(self) -> int:
        with self._cond:
            return self._outstanding()

    def wait(self, timeout: float | None = None) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._outstanding() == 0, timeout)

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            cancelled = self._waiting()
            for job in cancelled:
                self._progress[job.id].update(status="cancelled", position=None, finished_at=datetime.now())
            self._cond.notify_all()
        for job in cancelled:
            self._notify(job)

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # --- Inside the lock -----------------------------------------------------

    def _waiting(self) -> list[Job]:
        return [j for j in self._jobs if j.status == "queued"]

    def _outstanding(self) -> int:
        return sum(j.status in ("queued", "running") for j in self._jobs)

    # --- The worker thread -----------------------------------------------------

    def _work(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._stopped or self._waiting())
                if self._stopped:  # stop() has already cancelled every waiting job
                    return
                job, *still_waiting = self._waiting()
                progress = self._progress[job.id]
                progress.update(status="running", started_at=datetime.now(), position=None)
                for n, other in enumerate(still_waiting, 1):
                    self._progress[other.id].update(position=n)
            self._notify(job)
            self._run(job, progress)
            self._notify(job)

    def _run(self, job: Job, progress: Progress) -> None:
        try:
            self._runner(job, progress)
            outcome = {"status": "done"}
        except Stopped:
            outcome = {"status": "cancelled"}
        except Exception as e:
            outcome = {"status": "failed", "error": str(e) or type(e).__name__}
        with self._cond:
            progress.update(**outcome, finished_at=datetime.now())
            self._cond.notify_all()  # wakes wait()

    def _notify(self, job: Job) -> None:
        if self._on_change is None:
            return
        try:
            self._on_change(job)
        except Exception:
            pass  # a broken listener must not stop the worker
