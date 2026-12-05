"""Throwaway spike (H3N-277): a main agent delegates research to parallel sub-agents.

The main agent splits one free-text prompt into at most 3 tasks and calls its
`delegate` tool once per task. Calls made in the same turn run in parallel
threads. Each sub-agent works in its own E2B sandbox with the same three tools
as the single-agent spike, kills the sandbox, and returns a structured report.
The main agent answers from the reports.

    uv run main.py ["PROMPT"]
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from dotenv import load_dotenv
from e2b import CommandExitException, Sandbox
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

DEFAULT_PROMPT = (
    "What is the latest version of the e2b package (https://pypi.org/pypi/e2b/json), "
    "and what changed in the newest langgraph release "
    "(https://github.com/langchain-ai/langgraph/releases.atom)?"
)
DEFAULT_MODEL = "gpt-5.4-mini"
NOTES_PATH = "/home/user/notes.md"  # where each sub-agent writes its notes
SANDBOX_TIMEOUT_S = 300
MAX_TOOL_OUTPUT = 4000
MAX_SUBAGENTS = 3
MAIN_MAX_TURNS = 6
SUB_MAX_TURNS = 15
OUTPUTS_DIR = Path(__file__).parent / "outputs"


# --- Settings and shared models (copied from single-agent/, kept independent) --


class Settings(BaseModel):
    """Values read from the repo root's .env. Keys must be present and non-empty."""

    openai_api_key: Annotated[str, Field(min_length=1, repr=False)]
    e2b_api_key: Annotated[str, Field(min_length=1, repr=False)]
    openai_model: str = DEFAULT_MODEL


def load_settings() -> Settings:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # the repo root's .env
    raw = {
        "openai_api_key": os.environ.get("OPENAI_API_KEY", ""),
        "e2b_api_key": os.environ.get("E2B_API_KEY", ""),
    }
    if os.environ.get("OPENAI_MODEL"):
        raw["openai_model"] = os.environ["OPENAI_MODEL"]
    try:
        return Settings.model_validate(raw)
    except ValidationError as err:
        missing = sorted({str(e["loc"][0]).upper() for e in err.errors()})
        sys.exit(f"[error] missing in .env: {', '.join(missing)}")


def truncate(text: str) -> str:
    if len(text) <= MAX_TOOL_OUTPUT:
        return text
    return text[:MAX_TOOL_OUTPUT] + f"\n...[truncated: {len(text)} characters in total]"


class BashResult(BaseModel):
    exit_code: int
    stdout: str = ""
    stderr: str = ""

    def render(self) -> str:
        return f"exit_code: {self.exit_code}\nstdout:\n{self.stdout}\nstderr:\n{self.stderr}"


class RunBashArgs(BaseModel):
    command: str = Field(description="A bash command to run inside the sandbox.")


class ReadFileArgs(BaseModel):
    path: str = Field(description="Absolute path of a file inside the sandbox.")


class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]


# --- Output: whole lines, tagged with who and when ---------------------------

_t0 = time.monotonic()
_print_lock = threading.Lock()


def log(who: str, msg: str) -> None:
    with _print_lock:
        print(f"[{who:<5} +{time.monotonic() - _t0:5.1f}s] {msg}", flush=True)


# --- Every sandbox the run creates, so Ctrl-C can kill them all ---------------


class Stopped(Exception):
    """The run was interrupted; sub-agents stop at their next tool call."""


class SandboxRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: dict[str, Sandbox] = {}
        self.stopped = threading.Event()

    def add(self, sandbox: Sandbox) -> None:
        with self._lock:
            if not self.stopped.is_set():
                self._live[sandbox.sandbox_id] = sandbox
                return
        sandbox.kill()  # created while the run was being stopped
        raise Stopped("run interrupted")

    def kill(self, sandbox: Sandbox) -> bool:
        with self._lock:
            live = self._live.pop(sandbox.sandbox_id, None)
        if live is not None:
            live.kill()
        return live is not None

    def stop_and_kill_all(self) -> list[str]:
        self.stopped.set()
        with self._lock:
            live, self._live = list(self._live.values()), {}
        for sandbox in live:
            sandbox.kill()
        return [s.sandbox_id for s in live]


# --- The agent loop, shared by the main agent and the sub-agents --------------


def build_loop(model, tools: list[BaseTool], system_prompt: str, pool: ThreadPoolExecutor | None = None):
    """A tool-calling loop. With a pool, one turn's tool calls run in parallel."""
    tools_by_name = {t.name: t for t in tools}

    def run_call(call: dict) -> ToolMessage:
        try:
            output = tools_by_name[call["name"]].invoke(call["args"])
        except Stopped:
            raise
        except Exception as e:  # bad args or an SDK error: report it to the agent
            output = f"Tool {call['name']} failed: {e}"
        return ToolMessage(content=output, tool_call_id=call["id"])

    def llm_call(state: AgentState) -> dict:
        return {"messages": [model.invoke([SystemMessage(system_prompt), *state.messages])]}

    def tool_node(state: AgentState) -> dict:
        calls = state.messages[-1].tool_calls
        if pool is None or len(calls) == 1:
            return {"messages": [run_call(c) for c in calls]}
        futures = [pool.submit(run_call, c) for c in calls]
        return {"messages": [f.result() for f in futures]}

    def should_continue(state: AgentState) -> str:
        return "tool_node" if state.messages[-1].tool_calls else END

    builder = StateGraph(AgentState)
    builder.add_node("llm_call", llm_call)
    builder.add_node("tool_node", tool_node)
    builder.add_edge(START, "llm_call")
    builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    builder.add_edge("tool_node", "llm_call")
    return builder.compile()


# --- Sub-agent ---------------------------------------------------------------


class ReportSummary(BaseModel):
    """What the model fills in from the notes file."""

    answered: bool = Field(description="True only if the notes actually answer the task.")
    answer: str = Field(description="A short answer, using only the notes. If not answered, say why.")
    facts: list[str] = Field(description="Key facts from the notes, each short, with exact figures.")


class SubAgentReport(BaseModel):
    name: str
    task: str
    url: str
    status: Literal["done", "failed"]
    answer: str = ""
    facts: list[str] = []
    notes: str = ""
    error: str | None = None
    seconds: float


SUB_PROMPT = f"""You are a research sub-agent working in an isolated Linux sandbox.
You have one task: answer the question from the given URL.

1. Call create_sandbox.
2. Download the URL to a file with run_bash, e.g. `curl -sSL "<url>" -o page.txt`.
3. Inspect it with grep, head, sed or python3. Never print a whole page.
4. Write the facts that answer the question to {NOTES_PATH}, with exact figures
   such as version numbers and dates. If the page could not be fetched or does
   not answer the question, write what went wrong there instead.
5. Call read_file on {NOTES_PATH}, then stop calling tools.
"""

SUMMARY_PROMPT = """Fill in a report from the notes below. Use only the notes, never
your own knowledge. Set answered to false if the notes do not answer the question,
for example because the page could not be fetched."""


class SubSession:
    """One sub-agent's sandbox and tools."""

    def __init__(self, name: str, settings: Settings, registry: SandboxRegistry) -> None:
        self.name, self.settings, self.registry = name, settings, registry
        self.sandbox: Sandbox | None = None

    def _check(self) -> None:
        if self.registry.stopped.is_set():
            raise Stopped("run interrupted")

    def create(self) -> str:
        self._check()
        if self.sandbox is None:
            sandbox = Sandbox.create(timeout=SANDBOX_TIMEOUT_S, api_key=self.settings.e2b_api_key)
            self.registry.add(sandbox)
            self.sandbox = sandbox
            log(self.name, f"create_sandbox -> {sandbox.sandbox_id}")
            return f"Sandbox {sandbox.sandbox_id} created."
        return f"Sandbox {self.sandbox.sandbox_id} is already running; use it."

    def run_bash(self, command: str) -> str:
        self._check()
        if self.sandbox is None:
            return "No sandbox yet. Call create_sandbox first."
        try:
            r = self.sandbox.commands.run(command)
            result = BashResult(exit_code=r.exit_code, stdout=r.stdout, stderr=r.stderr)
        except CommandExitException as e:
            result = BashResult(exit_code=e.exit_code, stdout=e.stdout or "", stderr=e.stderr or "")
        first = command.strip().splitlines()[0] if command.strip() else ""
        log(self.name, f"run_bash: {first[:80]}{'...' if len(first) > 80 else ''}      exit {result.exit_code}")
        return truncate(result.render())

    def read_file(self, path: str) -> str:
        self._check()
        log(self.name, f"read_file: {path}")
        if self.sandbox is None:
            return "No sandbox yet. Call create_sandbox first."
        try:
            return truncate(self.sandbox.files.read(path))
        except Exception as e:
            return f"Could not read {path}: {e}"

    def tools(self) -> list[BaseTool]:
        @tool
        def create_sandbox() -> str:
            """Create your E2B sandbox. Call this once, before any other tool."""
            return self.create()

        @tool(args_schema=RunBashArgs)
        def run_bash(command: str) -> str:
            """Run a bash command in the sandbox and return its exit code, stdout and stderr."""
            return self.run_bash(command)

        @tool(args_schema=ReadFileArgs)
        def read_file(path: str) -> str:
            """Return the contents of a file in the sandbox."""
            return self.read_file(path)

        return [create_sandbox, run_bash, read_file]


def run_subagent(name: str, question: str, url: str, settings: Settings, registry: SandboxRegistry) -> SubAgentReport:
    start = time.monotonic()
    session = SubSession(name, settings, registry)
    model = ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key)
    tools = session.tools()
    graph = build_loop(model.bind_tools(tools), tools, SUB_PROMPT)

    status, error, answer, facts, notes = "failed", None, "", [], ""
    try:
        graph.invoke(
            {"messages": [HumanMessage(f"URL: {url}\nQuestion: {question}")]},
            {"recursion_limit": 2 * SUB_MAX_TURNS},
        )
        if session.sandbox is None or not session.sandbox.files.exists(NOTES_PATH):
            error = "notes file missing"
        else:
            notes = session.sandbox.files.read(NOTES_PATH)
            summary = model.with_structured_output(ReportSummary).invoke(
                [SystemMessage(SUMMARY_PROMPT), HumanMessage(f"Question: {question}\n\nNotes:\n{notes}")]
            )
            answer, facts = summary.answer, summary.facts
            if summary.answered:
                status = "done"
            else:
                error = f"notes do not answer the task: {summary.answer}"
    except GraphRecursionError:
        error = f"reached {SUB_MAX_TURNS} turns"
    except Exception as e:  # includes Stopped
        error = f"{type(e).__name__}: {e}"
    finally:
        killed = session.sandbox is not None and registry.kill(session.sandbox)

    report = SubAgentReport(
        name=name, task=question, url=url, status=status, answer=answer, facts=facts,
        notes=notes, error=error, seconds=round(time.monotonic() - start, 1),
    )
    shown = (answer if status == "done" else error or "").replace("\n", " ")
    log(name, f"report: {status}, {shown[:90]}   ({'sandbox killed' if killed else 'no sandbox'})")
    return report


# --- Main agent --------------------------------------------------------------


class DelegateArgs(BaseModel):
    question: str = Field(description="One specific research question for a sub-agent.")
    url: str = Field(description="The page the sub-agent should read to answer it.")


MAIN_PROMPT = f"""You orchestrate research sub-agents. You cannot browse or run commands yourself.

1. Split the user's request into independent research tasks: each one question
   plus the single URL that answers it. Use the URLs the user gave. At most
   {MAX_SUBAGENTS} tasks.
2. Call `delegate` once per task, ALL IN THE SAME TURN, so they run in parallel.
3. Each call returns a report with a status, an answer, facts and notes.
4. Write the final answer using only facts from the reports. If a task failed,
   say which one and why. Do not fill gaps from your own knowledge.
"""


class Orchestrator:
    """Holds what the main agent's delegate tool needs, and what it produced."""

    def __init__(self, settings: Settings, registry: SandboxRegistry) -> None:
        self.settings, self.registry = settings, registry
        self.reports: list[SubAgentReport] = []
        self.started = 0
        self._lock = threading.Lock()

    def delegate(self, question: str, url: str) -> str:
        with self._lock:
            if self.started >= MAX_SUBAGENTS:
                log("main", f"refused delegate: {question[:60]}  (limit of {MAX_SUBAGENTS})")
                return f"Refused: limit of {MAX_SUBAGENTS} sub-agents reached."
            self.started += 1
            name = f"sub-{self.started}"
        log("main", f"delegate {name}: {question[:70]}  ({urlparse(url).netloc or url})")
        report = run_subagent(name, question, url, self.settings, self.registry)
        with self._lock:
            self.reports.append(report)
        return truncate(report.model_dump_json(indent=1))

    def tools(self) -> list[BaseTool]:
        @tool(args_schema=DelegateArgs)
        def delegate(question: str, url: str) -> str:
            """Send one research task to a sub-agent and wait for its report."""
            return self.delegate(question, url)

        return [delegate]


def save_run(answer: str, reports: list[SubAgentReport]) -> Path:
    run_dir = OUTPUTS_DIR / f"run-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "answer.md").write_text(answer + "\n")
    for r in reports:
        (run_dir / f"report-{r.name}.json").write_text(r.model_dump_json(indent=2) + "\n")
    return run_dir


def main() -> int:
    global _t0
    parser = argparse.ArgumentParser(description="Orchestrator agent with parallel sandbox sub-agents")
    parser.add_argument("prompt", nargs="?", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    settings = load_settings()
    registry = SandboxRegistry()
    pool = ThreadPoolExecutor(max_workers=MAX_SUBAGENTS + 1)
    orch = Orchestrator(settings, registry)
    model = ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key)
    tools = orch.tools()
    agent = build_loop(model.bind_tools(tools), tools, MAIN_PROMPT, pool=pool)

    def on_sigint(signum, frame):
        # Stop at once: sub-agents raise Stopped at their next tool call.
        # A repeat Ctrl-C (uv forwards one too) is ignored so it can't cut the cleanup short.
        if registry.stopped.is_set():
            return
        print("\n[run] interrupted, stopping sub-agents", flush=True)
        for sid in registry.stop_and_kill_all():
            print(f"[sandbox] killed {sid}", flush=True)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_sigint)

    _t0 = time.monotonic()
    print(f"[run] model={settings.openai_model}\n[run] prompt={args.prompt}", flush=True)
    answer, exit_code = "", 1
    try:
        try:
            final = agent.invoke(
                {"messages": [HumanMessage(args.prompt)]}, {"recursion_limit": 2 * MAIN_MAX_TURNS}
            )
            answer = str(final["messages"][-1].content)
            print(f"[answer] {answer}", flush=True)
        except GraphRecursionError:
            print(f"[error] main agent reached {MAIN_MAX_TURNS} turns without finishing", flush=True)

        if orch.started == 0:
            print("[error] the main agent never delegated a task", flush=True)
            return 1
        run_dir = save_run(answer or "(no answer: the main agent did not finish)", orch.reports)
        files = ", ".join(["answer.md"] + [f"report-{r.name}.json" for r in orch.reports])
        print(f"[saved] {run_dir.relative_to(Path(__file__).parent)}/  ({files})", flush=True)

        done = sum(r.status == "done" for r in orch.reports)
        print(f"[run] {done} of {len(orch.reports)} tasks done", flush=True)
        exit_code = 0 if answer and done == len(orch.reports) else 1
        return exit_code
    except KeyboardInterrupt:
        for sid in registry.stop_and_kill_all():  # in case the handler didn't run
            print(f"[sandbox] killed {sid}", flush=True)
        pool.shutdown(wait=True, cancel_futures=True)  # sub-agents stop at their next tool call
        for sid in registry.stop_and_kill_all():  # anything created during the stop
            print(f"[sandbox] killed {sid}", flush=True)
        return 130
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    sys.exit(main())
