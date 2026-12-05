"""Offline tests for agent.py: settings, truncate and the tool-calling loop."""

import ast
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

import agent
from agent import Stopped, build_loop, load_settings, truncate


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@tool
def echo(text: str) -> str:
    """Echo the text."""
    return f"echo: {text}"


@tool
def boom() -> str:
    """Always fails."""
    raise RuntimeError("kaput")


@tool
def stop() -> str:
    """Stops the run."""
    raise Stopped("user stopped")


def test_on_tool_gets_name_args_output_and_turn():
    model = FakeMessagesListChatModel(
        responses=[call("echo", {"text": "a"}, "1"), call("echo", {"text": "b"}, "2"), AIMessage("done")]
    )
    seen = []
    graph = build_loop(model, [echo], "system", on_tool=lambda *a: seen.append(a))
    final = graph.invoke({"messages": [HumanMessage("go")]})
    assert seen == [("echo", {"text": "a"}, "echo: a", 1), ("echo", {"text": "b"}, "echo: b", 2)]
    assert final["messages"][-1].content == "done"


def test_tool_error_becomes_text():
    model = FakeMessagesListChatModel(responses=[call("boom", {}, "1"), AIMessage("ok")])
    final = build_loop(model, [boom], "system").invoke({"messages": [HumanMessage("go")]})
    tool_msg = next(m for m in final["messages"] if isinstance(m, ToolMessage))
    assert "kaput" in tool_msg.content


def test_stopped_propagates():
    model = FakeMessagesListChatModel(responses=[call("stop", {}, "1"), AIMessage("never")])
    with pytest.raises(Stopped):
        build_loop(model, [stop], "system").invoke({"messages": [HumanMessage("go")]})


def test_truncate():
    assert truncate("abc") == "abc"
    cut = truncate("x" * 10, limit=4)
    assert cut.startswith("xxxx\n") and "10 characters" in cut
    assert len(truncate("y" * 5000)) < 4100


def test_env_wins_over_dotenv_and_missing_file_is_fine(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=from-file\n")
    monkeypatch.setattr(agent, "ENV_PATH", env_file)
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    monkeypatch.setenv("E2B_API_KEY", "e2b-env")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    settings = load_settings()
    assert settings.openai_api_key == "from-env"
    assert settings.openai_model == agent.DEFAULT_MODEL
    assert "from-env" not in repr(settings)

    monkeypatch.setattr(agent, "ENV_PATH", tmp_path / "missing.env")
    assert load_settings().e2b_api_key == "e2b-env"


def test_missing_keys_exit_naming_them(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        load_settings()
    assert "OPENAI_API_KEY" in str(exc.value) and "E2B_API_KEY" in str(exc.value)


def test_agent_imports_no_prebuilt_helpers():
    tree = ast.parse(Path(agent.__file__).read_text())
    modules = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in modules if m.startswith(("langgraph.prebuilt", "deepagents"))]
