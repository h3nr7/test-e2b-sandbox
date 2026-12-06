"""Offline tests for stage1_fetch.py: the User-Agent, response handling, 429 retries and skipping."""

import io
import json
import urllib.error
import urllib.parse

import pytest

import common
import stage1_fetch
from stage1_fetch import fetch_article, user_agent

UA = "graph-rag-spike/0.1 (learning project)"


class Response(io.BytesIO):
    """Enough of an HTTP response for `with urlopen(...) as r: r.read()`."""


def page(extract=None, missing=False) -> Response:
    p = {"title": "X"}
    if missing:
        p["missing"] = True
    if extract is not None:
        p["extract"] = extract
    return Response(json.dumps({"batchcomplete": True, "query": {"pages": [p]}}).encode())


def too_many(retry_after: str | None) -> urllib.error.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return urllib.error.HTTPError("https://en.wikipedia.org", 429, "Too Many Requests", headers, None)


@pytest.fixture
def server(monkeypatch):
    """Replace the network: queue answers (responses or exceptions); record requests and sleeps."""
    state = {"answers": [], "requests": [], "sleeps": []}

    def fake_urlopen(request, timeout=None):
        state["requests"].append(request)
        answer = state["answers"].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(stage1_fetch.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(stage1_fetch.time, "sleep", lambda s: state["sleeps"].append(s))
    return state


def test_user_agent():
    assert user_agent(None) == UA
    assert user_agent("") == UA
    assert user_agent("me@example.org") == "graph-rag-spike/0.1 (learning project; me@example.org)"


def test_returns_text_and_sends_the_right_request(server):
    server["answers"] = [page("Some article text.")]
    assert fetch_article("John Whittingdale", UA) == "Some article text."
    request = server["requests"][0]
    assert request.get_header("User-agent") == UA
    url = urllib.parse.urlsplit(request.full_url)
    assert (url.scheme, url.netloc, url.path) == ("https", "en.wikipedia.org", "/w/api.php")
    assert dict(urllib.parse.parse_qsl(url.query)) == {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
        "titles": "John Whittingdale",
    }


def test_missing_page_returns_none(server):
    server["answers"] = [page(missing=True)]
    assert fetch_article("No Such Page", UA) is None


def test_page_without_text_returns_none(server):
    server["answers"] = [page("  \n ")]
    assert fetch_article("Empty", UA) is None
    server["answers"] = [page()]
    assert fetch_article("No extract field", UA) is None


def test_429_waits_retry_after_then_retries(server):
    server["answers"] = [too_many("7"), too_many(None), too_many("500"), page("finally")]
    assert fetch_article("Busy", UA) == "finally"
    assert server["sleeps"] == [7, 10, 90]  # as told; 10 when absent; at most 90
    assert len(server["requests"]) == 4


def test_429_gives_up_after_six_tries(server):
    server["answers"] = [too_many("1") for _ in range(6)]
    with pytest.raises(urllib.error.HTTPError):
        fetch_article("Always busy", UA)
    assert len(server["requests"]) == 6


def test_other_http_errors_raise_at_once(server):
    server["answers"] = [urllib.error.HTTPError("u", 500, "Server Error", {}, None)]
    with pytest.raises(urllib.error.HTTPError):
        fetch_article("Broken", UA)
    assert len(server["requests"]) == 1


def test_main_fetches_once_then_skips(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage1_fetch, "WIKI_DIR", tmp_path / "wiki")
    monkeypatch.setattr(common, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("WIKI_CONTACT", raising=False)
    calls, sleeps = [], []
    monkeypatch.setattr(stage1_fetch, "fetch_article", lambda title, ua: calls.append((title, ua)) or f"text of {title}")
    monkeypatch.setattr(stage1_fetch.time, "sleep", sleeps.append)

    monkeypatch.setattr("sys.argv", ["stage1_fetch.py", "--limit", "3"])
    stage1_fetch.main()
    files = sorted((tmp_path / "wiki").glob("*.txt"))
    assert len(files) == 3 and all(f.read_text().startswith("text of ") for f in files)
    assert [ua for _, ua in calls] == [UA] * 3
    assert sleeps == [6.2, 6.2]  # paced between requests, not before the first
    assert "fetched 3, skipped 0, missing 0" in capsys.readouterr().out

    calls.clear()
    stage1_fetch.main()
    assert calls == []
    assert "fetched 0, skipped 3, missing 0" in capsys.readouterr().out


def test_main_reports_missing_pages(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage1_fetch, "WIKI_DIR", tmp_path / "wiki")
    monkeypatch.setattr(common, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setenv("WIKI_CONTACT", "someone")
    sleeps = []
    monkeypatch.setattr(stage1_fetch, "fetch_article", lambda title, ua: None)
    monkeypatch.setattr(stage1_fetch.time, "sleep", sleeps.append)
    monkeypatch.setattr("sys.argv", ["stage1_fetch.py", "--limit", "2"])
    stage1_fetch.main()
    assert list((tmp_path / "wiki").glob("*.txt")) == []
    assert sleeps == [0.5]  # the faster rate with contact details
    assert "fetched 0, skipped 0, missing 2" in capsys.readouterr().out
