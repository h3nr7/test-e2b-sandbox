"""Offline tests for the Job model and the progress.md writer and readers."""

import re
import threading
from datetime import datetime
from pathlib import Path

from progress import Job, Progress, list_progress, member_dir, read_progress, reset_stale, slugify


def make_job(job_id: int = 1, member: str = "Diane Abbott", **fields) -> Job:
    return Job(id=job_id, member_id=172, member=member, slug=slugify(member), queued_at=datetime.now(), **fields)


def test_slugify_drops_titles():
    assert slugify("Ms Diane Abbott") == slugify("Diane Abbott") == "diane-abbott"
    assert slugify("Sir Ed Davey") == "ed-davey"
    assert slugify("Dr. Rosena Allin-Khan") == "rosena-allin-khan"
    assert slugify("Dame Siobhain McDonagh") == "siobhain-mcdonagh"
    assert slugify("Miss Sarah Dyke") == "sarah-dyke"


def test_member_dir(tmp_path: Path):
    assert member_dir("diane-abbott", tmp_path) == tmp_path / "diane-abbott"


def test_new_job_shows_queued_position_and_name(tmp_path: Path):
    progress = Progress(make_job(position=2), root=tmp_path)
    progress.update()
    assert progress.path == tmp_path / "diane-abbott" / "progress.md"
    text = progress.path.read_text()
    assert text.startswith("# Research progress: Diane Abbott\n")
    assert "- Status: queued (position 2)\n" in text
    assert "- Job: 1\n" in text
    assert read_progress("diane-abbott", tmp_path) == text


def test_running_job_shows_turn_and_numbered_steps(tmp_path: Path):
    progress = Progress(make_job(position=1), root=tmp_path)
    progress.update()
    progress.update(status="running", position=None, turn=3, started_at=datetime.now(), sandbox_id="sbx1")
    progress.step("Fetch the official record", "exit 0")
    progress.step("Fetch the Wikipedia extract", "exit 0")
    text = progress.path.read_text()
    assert "- Status: running\n" in text
    assert "position" not in text
    assert "- Turn: 3 of 20\n" in text
    assert "- Sandbox: sbx1\n" in text
    assert re.search(
        r"## Steps\n\n1\. \d\d:\d\d:\d\d Fetch the official record \(exit 0\)\n"
        r"2\. \d\d:\d\d:\d\d Fetch the Wikipedia extract \(exit 0\)\n",
        text,
    )


def test_error_files_and_summary_are_rendered(tmp_path: Path):
    progress = Progress(make_job(), root=tmp_path)
    assert "- Error:" not in progress.render()
    assert "(none yet)" in progress.render()
    progress.update(status="failed", error="boom", files=["personal.md"], summary="Three lines.")
    text = progress.path.read_text()
    assert "- Error: boom\n" in text
    assert "## Files\n\n- personal.md\n" in text
    assert "## Summary\n\nThree lines.\n" in text


def test_second_job_overwrites_progress_but_not_other_files(tmp_path: Path):
    first = Progress(make_job(1), root=tmp_path)
    first.update(status="running")
    first.step("first job step one", "exit 0")
    first.update(status="done")
    other = member_dir("diane-abbott", tmp_path) / "personal.md"
    other.write_text("keep me\n")

    second = Progress(make_job(2), root=tmp_path)
    second.update()
    text = second.path.read_text()
    assert "first job step one" not in text
    assert "- Job: 2\n" in text
    assert "- Status: queued\n" in text
    assert other.read_text() == "keep me\n"
    # only the two files, no temporary file left behind
    assert sorted(p.name for p in other.parent.iterdir()) == ["personal.md", "progress.md"]


def test_progress_is_thread_safe(tmp_path: Path):
    progress = Progress(make_job(), root=tmp_path)
    progress.update(status="running")

    def add_steps(who: str) -> None:
        for i in range(25):
            progress.step(f"{who} {i}")

    threads = [threading.Thread(target=add_steps, args=(w,)) for w in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    text = progress.path.read_text()
    numbers = re.findall(r"^(\d+)\. ", text, flags=re.M)
    assert numbers == [str(n) for n in range(1, 51)]


def test_read_progress_missing(tmp_path: Path):
    assert read_progress("nobody", tmp_path) is None


def test_list_progress_reads_files_on_disk(tmp_path: Path):
    Progress(make_job(1, position=1), root=tmp_path).update()
    Progress(make_job(2, member="Ed Davey"), root=tmp_path).update(status="running")
    (tmp_path / "no-progress").mkdir()  # a folder without progress.md is skipped
    lines = list_progress(tmp_path)
    assert len(lines) == 2
    assert lines[0].startswith("Diane Abbott: queued (position 1), updated ")
    assert lines[1].startswith("Ed Davey: running, updated ")
    assert list_progress(tmp_path / "missing") == []


def test_reset_stale_cancels_running_and_queued_only(tmp_path: Path):
    Progress(make_job(1), root=tmp_path).update(status="running")
    Progress(make_job(2, member="Ed Davey", position=1), root=tmp_path).update()
    Progress(make_job(3, member="Keir Starmer"), root=tmp_path).update(status="done")
    done_before = read_progress("keir-starmer", tmp_path)

    assert sorted(reset_stale(tmp_path)) == ["diane-abbott", "ed-davey"]
    running = read_progress("diane-abbott", tmp_path)
    assert "- Status: cancelled\n" in running
    assert "- Status: running" not in running
    assert "- Status: cancelled\n" in read_progress("ed-davey", tmp_path)
    assert read_progress("keir-starmer", tmp_path) == done_before
    assert reset_stale(tmp_path) == []
