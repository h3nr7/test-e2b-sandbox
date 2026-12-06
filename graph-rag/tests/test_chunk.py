"""Offline tests for stage2_chunk.py: packing lines into chunks, cutting the tail sections, the output file."""

import json

import pytest

import stage2_chunk
from stage2_chunk import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("Line one.\nLine two.") == ["Line one.\nLine two."]


def test_lines_are_packed_up_to_the_size():
    lines = ["a" * 40, "b" * 40, "c" * 40]
    chunks = chunk_text("\n".join(lines), size=90)
    assert chunks == ["a" * 40 + "\n" + "b" * 40, "c" * 40]
    assert all(len(c) <= 90 for c in chunks)


def test_a_longer_line_is_its_own_chunk():
    long = "x" * 150
    assert chunk_text(f"short\n{long}\nend", size=100) == ["short", long, "end"]


def test_default_size_is_4000():
    text = "\n".join(["w" * 999] * 10)  # 1000 characters per line with its line break
    chunks = chunk_text(text)
    assert len(chunks) == 3
    assert all(len(c) <= 4000 for c in chunks)


@pytest.mark.parametrize(
    "heading",
    ["== References ==", "== External links ==", "=== See also ===", "== Notes ==", "==Further reading=="],
)
def test_everything_from_a_tail_heading_is_dropped(heading):
    text = f"Intro.\n\n== Early life ==\nBorn here.\n\n{heading}\nCited thing.\n\n== Later ==\nGone too."
    chunks = chunk_text(text)
    assert chunks == ["Intro.\n\n== Early life ==\nBorn here."]


def test_a_heading_word_inside_a_sentence_is_kept():
    assert chunk_text("See also the notes below.\nReferences were made.") == [
        "See also the notes below.\nReferences were made."
    ]


def test_blank_chunks_are_skipped():
    assert chunk_text("\n\n   \n\n") == []
    assert chunk_text("x" * 50 + "\n\n\n\n" + "y" * 50, size=52) == ["x" * 50, "y" * 50]


def test_main_writes_chunks_jsonl(tmp_path, monkeypatch, capsys):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "39.txt").write_text("About him.\n\n== References ==\nRef.")
    (wiki / "163.txt").write_text("a" * 30 + "\n" + "b" * 30)
    out = tmp_path / "chunks.jsonl"
    monkeypatch.setattr(stage2_chunk, "WIKI_DIR", wiki)
    monkeypatch.setattr(stage2_chunk, "CHUNKS_FILE", out)
    monkeypatch.setattr(stage2_chunk, "CHUNK_SIZE", 40)

    stage2_chunk.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0] == {"id": "39:0", "member_id": 39, "name": "John Whittingdale", "text": "About him."}
    assert [(r["id"], r["member_id"], r["text"]) for r in rows[1:]] == [
        ("163:0", 163, "a" * 30),
        ("163:1", 163, "b" * 30),
    ]
    printed = capsys.readouterr().out
    assert "2 articles" in printed and "3 chunks" in printed

    (wiki / "163.txt").unlink()
    stage2_chunk.main()  # rewritten whole, not appended
    assert len(out.read_text().splitlines()) == 1


def test_main_without_articles_names_stage_1(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage2_chunk, "WIKI_DIR", tmp_path / "wiki")
    monkeypatch.setattr(stage2_chunk, "CHUNKS_FILE", tmp_path / "chunks.jsonl")
    with pytest.raises(SystemExit) as exc:
        stage2_chunk.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("[error]") and "stage1_fetch.py" in out
    assert not (tmp_path / "chunks.jsonl").exists()
