"""The shared tool-calling loop for the graph chat.

Copied from chat-jobs/agent.py (kept independent) without the E2B parts and
without `Stopped`; settings live in common.py. `build_loop` takes an optional
checkpointer, so the chat keeps its history between messages, and an
`on_tool` callback, so each lookup can be printed as it happens.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

MAX_TOOL_OUTPUT = 4000

OnTool = Callable[[str, dict, str, int], None]  # (tool name, args, output, model turn)


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    """Cut `text` to `limit` characters, saying how long it was."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated: {len(text)} characters in total]"


class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]


def build_loop(model, tools: list[BaseTool], system_prompt: str, *, checkpointer=None, on_tool: OnTool | None = None):
    """A tool-calling loop: llm_call -> tool_node -> llm_call ... until no tool calls."""
    tools_by_name = {t.name: t for t in tools}

    def run_call(call: dict, turn: int) -> ToolMessage:
        try:
            output = str(tools_by_name[call["name"]].invoke(call["args"]))
        except Exception as e:  # bad args or a tool error: report it to the model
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
