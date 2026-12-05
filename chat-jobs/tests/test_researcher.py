"""Offline tests for the researcher's pure parts and its sandbox handling, with a fake sandbox.

No model, no network, no keys: the fake sandbox stands in for E2B.
"""

from datetime import date, datetime
from types import SimpleNamespace

import pytest
from e2b.exceptions import SandboxNotRunningException, SandboxUnreachableException, TimeoutException

from agent import Settings
from knowledge import Knowledge
from progress import Job, Progress
from researcher import COMMAND_TIMEOUT_S, MAX_TURNS, Researcher, budget_hint, build_prompt, tools_used


def make_job(member_id: int = 5317, member: str = "Paul Davies") -> Job:
    return Job(id=1, member_id=member_id, member=member, slug=member.lower().replace(" ", "-"),
               status="running", queued_at=datetime(2026, 12, 5, 16, 0))


def make_researcher(tmp_path) -> Researcher:
    return Researcher(Settings(openai_api_key="x", e2b_api_key="x"), root=tmp_path)


# --- F1: the prompt names the right person ------------------------------------------


def test_prompt_uses_the_members_own_wikipedia_page_party_and_constituency():
    member = Knowledge.load().get(5317)
    prompt = build_prompt(make_job(), member, date(2026, 12, 5))
    assert "titles=Paul_Davies_%28Labour_politician%29" in prompt
    assert "titles=Paul_Davies\n" not in prompt and "titles=Paul_Davies " not in prompt
    assert "Labour" in prompt and "Colne Valley" in prompt
    assert "q=%22Paul+Davies%22+MP" in prompt  # the news query: "Paul Davies" MP
    assert "not found (no matching Wikipedia page)" in prompt


def test_prompt_without_a_snapshot_member_falls_back_to_the_name():
    prompt = build_prompt(make_job(999_999, "Jane Doe"), None, date(2026, 12, 5))
    assert "titles=Jane_Doe" in prompt and "q=%22Jane+Doe%22+MP" in prompt


# --- F7, F8: what the prompt tells the sub-agent to run -------------------------------


def test_each_browse_in_the_article_command_fits_the_command_limit():
    prompt = build_prompt(make_job(), None, date(2026, 12, 5))
    step5 = next(line for line in prompt.splitlines() if "browse \"$u\"" in line)
    assert "timeout 28 browse" in step5
    assert 3 * 28 < COMMAND_TIMEOUT_S


def test_children_line_has_a_fixed_format_and_is_checked():
    prompt = build_prompt(make_job(), None, date(2026, 12, 5))
    assert "- Children: <number> (<source>)" in prompt
    assert "grep -i 'children' personal.md" in prompt


# --- F5: the step budget counts the final reply -----------------------------------------


def test_budget_hint_counts_the_reply_as_a_step():
    assert MAX_TURNS == 20
    assert "Only" not in budget_hint(1)
    assert budget_hint(15).endswith("Only 4 left for tool calls: write any missing files now, then reply.")
    assert "Only 1 left" in budget_hint(18)
    assert budget_hint(19).endswith("No tool calls left: reply now.")
    assert "the final reply also takes one" in budget_hint(1)


# --- F9: which sandbox tools a command used ------------------------------------------


def test_tools_used_matches_whole_words_in_a_fixed_order():
    assert tools_used('n=0; while read -r u; do timeout 28 browse "$u"; done; python3 -c "x"') == ["python3", "browse"]
    assert tools_used("curl -sSL a > b.json && jq .value b.json") == ["curl", "jq"]
    assert tools_used("crawl https://x --out pages") == ["crawl"]
    assert tools_used("ls -l *.md; grep -c summary: news-*.md") == []
    assert tools_used("python3.11 x; mycurl; browser") == []


# --- F5, F9: the step line written to progress.md ------------------------------------------


class FakeCommands:
    def __init__(self, result=None, error=None, partial=""):
        self.result, self.error, self.partial = result, error, partial

    def run(self, command, cwd=None, timeout=None, on_stdout=None, on_stderr=None):
        if self.partial and on_stdout:
            on_stdout(self.partial)
        if self.error:
            raise self.error
        return self.result


def fake_sandbox(**kwargs):
    return SimpleNamespace(commands=FakeCommands(**kwargs))


def test_step_line_shows_exit_code_and_tools_and_a_failed_call_is_not_run(tmp_path):
    researcher = make_researcher(tmp_path)
    progress = Progress(make_job(), root=tmp_path)
    sandbox = fake_sandbox(result=SimpleNamespace(exit_code=0, stdout="ok", stderr=""))
    command = 'python3 -c "..." > links.txt; timeout 28 browse "$u" --out art1.txt'
    researcher._run_bash(sandbox, command)
    researcher._record_step(progress, "run_bash", {"command": command, "note": "Read the articles"})
    # The next call failed argument validation: run_bash never ran.
    researcher._record_step(progress, "run_bash", {"command": "ls"})
    assert progress.job.steps[0].endswith("Read the articles (exit 0; tools: python3, browse)")
    assert progress.job.steps[1].endswith("run_bash (not run)")


# --- F7: timeouts and a lost sandbox ----------------------------------------------------


def test_a_timeout_keeps_the_partial_output(tmp_path):
    researcher = make_researcher(tmp_path)
    out = researcher._run_bash(fake_sandbox(error=TimeoutException("deadline"), partial="--- art1\nsome text"), "x")
    assert out.startswith("exit_code: 124")
    assert "--- art1\nsome text" in out
    assert f"stopped after {COMMAND_TIMEOUT_S} seconds" in out


@pytest.mark.parametrize("error", [SandboxNotRunningException("gone"), SandboxUnreachableException("lost")])
def test_a_lost_sandbox_is_not_reported_as_a_timeout(tmp_path, error):
    researcher = make_researcher(tmp_path)
    progress = Progress(make_job(), root=tmp_path)
    out = researcher._run_bash(fake_sandbox(error=error), "curl x")
    researcher._record_step(progress, "run_bash", {"command": "curl x", "note": "Fetch"})
    assert "sandbox is not running" in out and "seconds" not in out
    assert progress.job.steps[0].endswith("Fetch (sandbox gone)")


# --- F6: a failed re-run keeps the earlier research -------------------------------------------


class FakeFiles:
    def __init__(self, files: dict[str, str] | None = None, error: Exception | None = None):
        self.files, self.error = files or {}, error

    def list(self, path, depth=1):
        if self.error:
            raise self.error
        return [SimpleNamespace(name=n) for n in self.files]

    def read(self, path):
        return self.files[path.rsplit("/", 1)[1]]


def old_research(tmp_path):
    folder = tmp_path / "paul-davies"
    folder.mkdir()
    for name in ("personal.md", "party.md", "news-2026.md", "progress.md"):
        (folder / name).write_text(f"old {name}")
    return folder


@pytest.mark.parametrize("files", [FakeFiles({}), FakeFiles({"notes.txt": "x"}), FakeFiles(error=SandboxNotRunningException("gone"))])
def test_no_new_files_keeps_the_old_ones(tmp_path, files):
    folder = old_research(tmp_path)
    researcher = make_researcher(tmp_path)
    try:
        assert researcher._copy_files(SimpleNamespace(files=files), "paul-davies") == []
    except SandboxNotRunningException:
        pass  # the sandbox is gone: the error still reaches the job
    assert sorted(p.name for p in folder.iterdir()) == ["news-2026.md", "party.md", "personal.md", "progress.md"]
    assert (folder / "personal.md").read_text() == "old personal.md"


def test_new_files_replace_the_old_research_but_not_progress(tmp_path):
    folder = old_research(tmp_path)
    researcher = make_researcher(tmp_path)
    sandbox = SimpleNamespace(files=FakeFiles({"personal.md": "new", "news-2025.md": "new", "progress.md": "no"}))
    assert researcher._copy_files(sandbox, "paul-davies") == ["news-2025.md", "personal.md"]
    assert sorted(p.name for p in folder.iterdir()) == ["news-2025.md", "personal.md", "progress.md"]
    assert (folder / "personal.md").read_text() == "new"
    assert (folder / "progress.md").read_text() == "old progress.md"
