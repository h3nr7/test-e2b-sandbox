"""Throwaway spike (H3N-275): a hand-built LangGraph agent drives an E2B sandbox.

The agent creates a sandbox, fetches a web page with bash, writes what it finds
to a notes file, reads that file back and answers from it. The script then
copies the notes file to outputs/ and always kills the sandbox.

    uv run main.py [URL] [QUESTION]
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from e2b import CommandExitException, Sandbox
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

DEFAULT_URL = "https://github.com/langchain-ai/langgraph/releases.atom"
DEFAULT_QUESTION = "What changed in the newest version?"
DEFAULT_MODEL = "gpt-5.4-mini"

NOTES_PATH = "/home/user/notes.md"  # where the agent is told to write its notes
CHECK_PATH = NOTES_PATH  # where the script looks for them when the loop ends
MAX_TURNS = 25  # model turns; each turn is a model step plus a tool step
SANDBOX_TIMEOUT_S = 300
MAX_TOOL_OUTPUT = 4000
OUTPUTS_DIR = Path(__file__).parent / "outputs"


# --- Settings --------------------------------------------------------------


class Settings(BaseModel):
    """Values read from .env. Keys must be present and non-empty."""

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


# --- Sandbox tools ---------------------------------------------------------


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


class SandboxSession:
    """Holds the one sandbox the agent may create. Only main() kills it."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.sandbox: Sandbox | None = None

    def create(self) -> str:
        if self.sandbox is None:
            self.sandbox = Sandbox.create(
                timeout=SANDBOX_TIMEOUT_S, api_key=self.settings.e2b_api_key
            )
            print(f"[tool] create_sandbox -> {self.sandbox.sandbox_id}")
            return f"Sandbox {self.sandbox.sandbox_id} created."
        print(f"[tool] create_sandbox -> {self.sandbox.sandbox_id} (already running)")
        return f"Sandbox {self.sandbox.sandbox_id} is already running; use it."

    def run_bash(self, command: str) -> str:
        if self.sandbox is None:
            return "No sandbox yet. Call create_sandbox first."
        try:
            r = self.sandbox.commands.run(command)
            result = BashResult(exit_code=r.exit_code, stdout=r.stdout, stderr=r.stderr)
        except CommandExitException as e:
            result = BashResult(exit_code=e.exit_code, stdout=e.stdout or "", stderr=e.stderr or "")
        first_line = command.strip().splitlines()[0] if command.strip() else ""
        shown = first_line if len(first_line) <= 100 else first_line[:97] + "..."
        print(f"[tool] run_bash: {shown}      exit {result.exit_code}")
        for line in (result.stdout or result.stderr).splitlines()[:5]:
            print(f"         | {line[:120]}")
        return truncate(result.render())

    def read_file(self, path: str) -> str:
        print(f"[tool] read_file: {path}")
        if self.sandbox is None:
            return "No sandbox yet. Call create_sandbox first."
        try:
            return truncate(self.sandbox.files.read(path))
        except Exception as e:  # missing file, permissions: tell the agent, don't crash
            return f"Could not read {path}: {e}"


def make_tools(session: SandboxSession) -> list[BaseTool]:
    @tool
    def create_sandbox() -> str:
        """Create the E2B sandbox. Call this once, before any other tool."""
        return session.create()

    @tool(args_schema=RunBashArgs)
    def run_bash(command: str) -> str:
        """Run a bash command in the sandbox and return its exit code, stdout and stderr."""
        return session.run_bash(command)

    @tool(args_schema=ReadFileArgs)
    def read_file(path: str) -> str:
        """Return the contents of a file in the sandbox."""
        return session.read_file(path)

    return [create_sandbox, run_bash, read_file]


# --- The graph -------------------------------------------------------------


class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]


SYSTEM_PROMPT = f"""You research a web page inside an isolated Linux sandbox.

Steps, in order:
1. Call create_sandbox.
2. Use run_bash to download the URL to a file, e.g. `curl -sL "<url>" -o page.txt`.
3. Inspect it with grep, head, sed or similar. Never print a whole page.
4. Write the facts that answer the question to {NOTES_PATH} with run_bash
   (e.g. a heredoc). Include exact figures such as version numbers and dates.
5. Call read_file on {NOTES_PATH}.
6. Answer the question using only what that file says. Do not use your own
   knowledge. If the file does not answer it, say so.
"""


def build_graph(session: SandboxSession, model_name: str, api_key: str):
    tools = make_tools(session)
    tools_by_name = {t.name: t for t in tools}
    model = ChatOpenAI(model=model_name, api_key=api_key).bind_tools(tools)

    def llm_call(state: AgentState) -> dict:
        return {"messages": [model.invoke([SystemMessage(SYSTEM_PROMPT), *state.messages])]}

    def tool_node(state: AgentState) -> dict:
        results = []
        for call in state.messages[-1].tool_calls:
            try:
                output = tools_by_name[call["name"]].invoke(call["args"])
            except Exception as e:  # bad args or an SDK error: report it to the agent
                output = f"Tool {call['name']} failed: {e}"
            results.append(ToolMessage(content=output, tool_call_id=call["id"]))
        return {"messages": results}

    def should_continue(state: AgentState) -> str:
        return "tool_node" if state.messages[-1].tool_calls else END

    builder = StateGraph(AgentState)
    builder.add_node("llm_call", llm_call)
    builder.add_node("tool_node", tool_node)
    builder.add_edge(START, "llm_call")
    builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    builder.add_edge("tool_node", "llm_call")
    return builder.compile()


# --- Entry point -----------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="E2B + LangGraph sandbox spike")
    parser.add_argument("url", nargs="?", default=DEFAULT_URL)
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    args = parser.parse_args()

    settings = load_settings()
    session = SandboxSession(settings)
    agent = build_graph(session, settings.openai_model, settings.openai_api_key)
    print(f"[run] model={settings.openai_model}\n[run] url={args.url}\n[run] question={args.question}")

    try:
        try:
            final = agent.invoke(
                {"messages": [HumanMessage(f"URL: {args.url}\nQuestion: {args.question}")]},
                {"recursion_limit": 2 * MAX_TURNS},
            )
        except GraphRecursionError:
            print(f"[error] stopped: the agent reached {MAX_TURNS} model turns without finishing")
            return 1

        print(f"[answer] {final['messages'][-1].content}")

        if session.sandbox is None or not session.sandbox.files.exists(CHECK_PATH):
            print(f"[error] notes file {CHECK_PATH} not found when the loop ended")
            return 1
        OUTPUTS_DIR.mkdir(exist_ok=True)
        out = OUTPUTS_DIR / f"notes-{datetime.now():%Y%m%d-%H%M%S}.md"
        out.write_text(session.sandbox.files.read(CHECK_PATH))
        print(f"[saved] {out.relative_to(Path(__file__).parent)}")
        return 0
    except KeyboardInterrupt:
        print("\n[run] interrupted")
        return 130
    finally:
        if session.sandbox is not None:
            session.sandbox.kill()
            print(f"[sandbox] killed {session.sandbox.sandbox_id}")


if __name__ == "__main__":
    sys.exit(main())
