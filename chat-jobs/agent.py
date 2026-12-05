"""Settings and the shared tool-calling loop for the chat agent and the researcher.

Copied from orchestrator/main.py (kept independent) without the thread pool.
`build_loop` adds an optional checkpointer, so the chat keeps its history
between messages, and an `on_tool` callback, so the researcher can push each
step to progress.md as it happens.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

DEFAULT_MODEL = "gpt-5.4-mini"
MAX_TOOL_OUTPUT = 4000
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"  # the repo root's .env

OnTool = Callable[[str, dict, str, int], None]


class Settings(BaseModel):
    """Keys from the environment or the repo root's .env. Keys must be non-empty."""

    openai_api_key: Annotated[str, Field(min_length=1, repr=False)]
    e2b_api_key: Annotated[str, Field(min_length=1, repr=False)]
    openai_model: str = DEFAULT_MODEL


def load_settings() -> Settings:
    # override=False: variables already set win; a missing file is not an error.
    load_dotenv(ENV_PATH, override=False)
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
        sys.exit(f"[error] missing in the environment or .env: {', '.join(missing)}")


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated: {len(text)} characters in total]"


class Stopped(Exception):
    """Raised by a tool to end the run at once (the job was cancelled)."""


class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]


def build_loop(model, tools: list[BaseTool], system_prompt: str, *, checkpointer=None, on_tool: OnTool | None = None):
    """A tool-calling loop: llm_call -> tool_node -> llm_call ... until no tool calls."""
    tools_by_name = {t.name: t for t in tools}

    def run_call(call: dict, turn: int) -> ToolMessage:
        try:
            output = str(tools_by_name[call["name"]].invoke(call["args"]))
        except Stopped:
            raise  # ends graph.invoke with the exception
        except Exception as e:  # bad args or an SDK error: report it to the model
            output = f"Tool {call['name']} failed: {e}"
        if on_tool is not None:
            on_tool(call["name"], call["args"], output, turn)
        return ToolMessage(content=output, tool_call_id=call["id"])

    def llm_call(state: AgentState) -> dict:
        return {"messages": [model.invoke([SystemMessage(system_prompt), *state.messages])]}

    def tool_node(state: AgentState) -> dict:
        turn = sum(isinstance(m, AIMessage) for m in state.messages)  # model turns so far
        return {"messages": [run_call(c, turn) for c in state.messages[-1].tool_calls]}

    def should_continue(state: AgentState) -> str:
        return "tool_node" if state.messages[-1].tool_calls else END

    builder = StateGraph(AgentState)
    builder.add_node("llm_call", llm_call)
    builder.add_node("tool_node", tool_node)
    builder.add_edge(START, "llm_call")
    builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    builder.add_edge("tool_node", "llm_call")
    return builder.compile(checkpointer=checkpointer)
