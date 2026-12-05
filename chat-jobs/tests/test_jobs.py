"""Offline tests for the FIFO job queue, using a fake runner in place of the researcher.

Each fake job blocks until the test opens its gate, so the tests decide exactly
when a job finishes, with no sleeps.
"""

import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pytest

from agent import Stopped
from jobs import MAX_OUTSTANDING, AlreadyQueued, JobQueue, QueueFull
from progress import Job, Progress, read_progress, slugify

TIMEOUT = 5  # seconds; only reached if something is broken

NAMES = ["Diane Abbott", "Ed Davey", "Keir Starmer", "Rishi Sunak", "Kemi Badenoch", "Nigel Farage"]


slug = slugify


class FakeRunner:
    """Records the order jobs run in, and how many ran at once.

    `started[slug]` is set when a job starts; the job then waits for
    `release[slug]`. `errors[slug]` makes that job raise instead of returning.
    """

    def __init__(self) -> None:
        self.started: defaultdict[str, threading.Event] = defaultdict(threading.Event)
        self.release: defaultdict[str, threading.Event] = defaultdict(threading.Event)
        self.errors: dict[str, Exception] = {}
        self.order: list[str] = []
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    def __call__(self, job: Job, progress: Progress) -> None:
        with self._lock:
            self.order.append(job.slug)
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.started[job.slug].set()
        try:
            assert self.release[job.slug].wait(TIMEOUT), f"{job.slug} was never released"
            progress.step("searched the news", "exit 0")
            progress.update(files=["personal.md"], summary=f"Research on {job.member}.")
            if job.slug in self.errors:
                raise self.errors[job.slug]
        finally:
            with self._lock:
                self.running -= 1

    def finish(self, name: str) -> None:
        self.release[slug(name)].set()

    def wait_started(self, name: str) -> None:
        assert self.started[slug(name)].wait(TIMEOUT), f"{name} never started"


@pytest.fixture
def runner():
    return FakeRunner()


@pytest.fixture
def make_queue(tmp_path: Path, runner: FakeRunner):
    """Builds a started queue on a temporary root, and shuts it down after the test."""
    queues: list[JobQueue] = []

    def make(**kwargs) -> JobQueue:
        queue = JobQueue(runner, root=tmp_path, **kwargs)
        queue.start()
        queues.append(queue)
        return queue

    yield make
    for queue in queues:
        queue.stop()
        for event in list(runner.release.values()):
            event.set()
        queue.join(TIMEOUT)


def status_line(tmp_path: Path, name: str) -> str:
    text = read_progress(slug(name), tmp_path)
    assert text is not None, f"no progress.md for {name}"
    return next(line for line in text.splitlines() if line.startswith("- Status: "))


def test_runs_jobs_in_submit_order_one_at_a_time(make_queue, runner: FakeRunner):
    queue = make_queue()
    jobs = [queue.submit(i, name) for i, name in enumerate(NAMES[:3], 1)]
    assert [j.id for j in jobs] == [1, 2, 3]
    for name in NAMES[:3]:
        runner.finish(name)
    assert queue.wait(TIMEOUT)
    assert runner.order == [slug(n) for n in NAMES[:3]]
    assert runner.max_running == 1
    assert [j.slug for j in queue.jobs()] == runner.order
    assert all(j.status == "done" and j.finished_at for j in queue.jobs())


def test_sixth_submit_raises_queue_full_and_writes_nothing(make_queue, runner: FakeRunner, tmp_path: Path):
    queue = make_queue()
    for i, name in enumerate(NAMES[:MAX_OUTSTANDING], 1):
        queue.submit(i, name)
    assert queue.outstanding() == MAX_OUTSTANDING
    with pytest.raises(QueueFull):
        queue.submit(6, NAMES[5])
    assert not (tmp_path / slug(NAMES[5])).exists()
    assert len(queue.jobs()) == MAX_OUTSTANDING

    runner.finish(NAMES[0])
    runner.wait_started(NAMES[1])  # the first job has finished by the time the second starts
    job = queue.submit(6, NAMES[5])
    assert job.status == "queued" and job.position == MAX_OUTSTANDING - 1


def test_capacity_can_be_lowered(make_queue):
    queue = make_queue(capacity=1)
    queue.submit(1, NAMES[0])
    with pytest.raises(QueueFull):
        queue.submit(2, NAMES[1])


def test_submit_for_queued_or_running_member_raises_already_queued(make_queue, runner: FakeRunner, tmp_path: Path):
    queue = make_queue()
    queue.submit(1, "Diane Abbott")
    queue.submit(2, "Ed Davey")
    runner.wait_started("Diane Abbott")
    with pytest.raises(AlreadyQueued):
        queue.submit(1, "Ms Diane Abbott")  # running; the same member by slug
    with pytest.raises(AlreadyQueued):
        queue.submit(2, "Ed Davey")  # queued
    assert len(queue.jobs()) == 2

    runner.finish("Diane Abbott")
    runner.wait_started("Ed Davey")
    assert "- Status: done" in read_progress("diane-abbott", tmp_path)
    again = queue.submit(1, "Diane Abbott")
    assert again.id == 3
    text = read_progress("diane-abbott", tmp_path)
    assert "- Job: 3" in text
    assert "- Status: queued (position 1)" in text
    assert "searched the news" not in text  # the old job's steps are gone


def test_submit_returns_quickly_while_a_job_runs(make_queue, runner: FakeRunner):
    queue = make_queue()
    queue.submit(1, NAMES[0])
    runner.wait_started(NAMES[0])
    began = time.perf_counter()
    queue.submit(2, NAMES[1])
    assert time.perf_counter() - began < 0.1


def test_queued_position_drops_when_the_job_ahead_starts(runner: FakeRunner, tmp_path: Path):
    queue = JobQueue(runner, root=tmp_path)  # not started: everything waits
    for i, name in enumerate(NAMES[:3], 1):
        queue.submit(i, name)
    assert status_line(tmp_path, NAMES[0]) == "- Status: queued (position 1)"
    assert status_line(tmp_path, NAMES[1]) == "- Status: queued (position 2)"
    assert status_line(tmp_path, NAMES[2]) == "- Status: queued (position 3)"

    queue.start()
    try:
        runner.wait_started(NAMES[0])
        assert status_line(tmp_path, NAMES[0]) == "- Status: running"
        assert status_line(tmp_path, NAMES[1]) == "- Status: queued (position 1)"
        assert status_line(tmp_path, NAMES[2]) == "- Status: queued (position 2)"
        assert queue.jobs()[0].position is None and queue.jobs()[0].started_at

        runner.finish(NAMES[0])
        runner.wait_started(NAMES[1])
        assert status_line(tmp_path, NAMES[2]) == "- Status: queued (position 1)"
    finally:
        queue.stop()
        for name in NAMES[:3]:
            runner.finish(name)
        queue.join(TIMEOUT)


def test_failed_job_records_error_and_queue_carries_on(make_queue, runner: FakeRunner, tmp_path: Path):
    runner.errors[slug(NAMES[0])] = RuntimeError("boom")
    queue = make_queue()
    first, second = queue.submit(1, NAMES[0]), queue.submit(2, NAMES[1])
    runner.finish(NAMES[0])
    runner.finish(NAMES[1])
    assert queue.wait(TIMEOUT)
    assert first.status == "failed" and first.error == "boom" and first.finished_at
    assert status_line(tmp_path, NAMES[0]) == "- Status: failed"
    assert "- Error: boom" in read_progress(slug(NAMES[0]), tmp_path)
    assert second.status == "done"
    assert status_line(tmp_path, NAMES[1]) == "- Status: done"


def test_runner_raising_stopped_marks_the_job_cancelled(make_queue, runner: FakeRunner, tmp_path: Path):
    runner.errors[slug(NAMES[0])] = Stopped()
    queue = make_queue()
    job = queue.submit(1, NAMES[0])
    runner.finish(NAMES[0])
    assert queue.wait(TIMEOUT)
    assert job.status == "cancelled" and job.error is None and job.finished_at
    assert status_line(tmp_path, NAMES[0]) == "- Status: cancelled"


def test_done_job_keeps_what_the_runner_wrote(make_queue, runner: FakeRunner, tmp_path: Path):
    queue = make_queue()
    queue.submit(1, NAMES[0])
    runner.finish(NAMES[0])
    assert queue.wait(TIMEOUT)
    text = read_progress(slug(NAMES[0]), tmp_path)
    assert "- Status: done" in text
    assert "searched the news (exit 0)" in text
    assert "- personal.md" in text
    assert f"Research on {NAMES[0]}." in text


def test_on_change_sees_running_then_done(make_queue, runner: FakeRunner):
    seen: list[tuple[str, str]] = []
    queue = make_queue(on_change=lambda job: seen.append((job.slug, job.status)))
    queue.submit(1, NAMES[0])
    runner.finish(NAMES[0])
    assert queue.wait(TIMEOUT)
    queue.stop()
    queue.join(TIMEOUT)  # on_change for "done" runs just after wait() can return
    assert seen == [(slug(NAMES[0]), "running"), (slug(NAMES[0]), "done")]


def test_on_change_that_raises_does_not_stop_later_jobs(make_queue, runner: FakeRunner):
    calls: list[str] = []

    def bad_on_change(job: Job) -> None:
        calls.append(job.status)
        raise ValueError("listener broke")

    queue = make_queue(on_change=bad_on_change)
    first, second = queue.submit(1, NAMES[0]), queue.submit(2, NAMES[1])
    runner.finish(NAMES[0])
    runner.finish(NAMES[1])
    assert queue.wait(TIMEOUT)
    assert first.status == second.status == "done"
    assert calls.count("running") == 2


def test_stop_cancels_waiting_jobs_and_refuses_submit(make_queue, runner: FakeRunner, tmp_path: Path):
    changes: list[tuple[str, str]] = []
    queue = make_queue(on_change=lambda job: changes.append((job.slug, job.status)))
    running = queue.submit(1, NAMES[0])
    waiting = [queue.submit(i, name) for i, name in enumerate(NAMES[1:3], 2)]
    runner.wait_started(NAMES[0])

    queue.stop()
    for job in waiting:
        assert job.status == "cancelled" and job.position is None
        assert status_line(tmp_path, job.member) == "- Status: cancelled"
        assert (job.slug, "cancelled") in changes
    assert running.status == "running"
    with pytest.raises(Exception):
        queue.submit(9, NAMES[5])
    assert not (tmp_path / slug(NAMES[5])).exists()

    queue.join(0.05)
    assert queue._thread.is_alive()  # still waiting for the running job
    runner.finish(NAMES[0])
    queue.join(TIMEOUT)
    assert not queue._thread.is_alive()
    assert running.status == "done"
    assert runner.order == [slug(NAMES[0])]  # the cancelled jobs never ran


def test_start_cancels_progress_left_running_by_an_earlier_session(tmp_path: Path, runner: FakeRunner):
    old = Job(id=1, member_id=172, member="Diane Abbott", slug="diane-abbott", queued_at=datetime.now())
    Progress(old, root=tmp_path).update(status="running", started_at=datetime.now())
    assert status_line(tmp_path, "Diane Abbott") == "- Status: running"

    queue = JobQueue(runner, root=tmp_path)
    queue.start()
    try:
        assert status_line(tmp_path, "Diane Abbott") == "- Status: cancelled"
    finally:
        queue.stop()
        queue.join(TIMEOUT)


def test_wait_reports_idle_and_times_out_while_running(make_queue, runner: FakeRunner):
    queue = make_queue()
    assert queue.wait(0.05) is True  # nothing submitted
    queue.submit(1, NAMES[0])
    runner.wait_started(NAMES[0])
    assert queue.wait(timeout=0.05) is False
    assert queue.outstanding() == 1
    runner.finish(NAMES[0])
    assert queue.wait(TIMEOUT) is True
    assert queue.outstanding() == 0
