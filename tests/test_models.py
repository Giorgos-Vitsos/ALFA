# documents and chunks saved and loaded as json lines
import json
from pathlib import Path

import pytest

from rag_fs.models import Chunk, Document, GoldSpan, load_jsonl, Query, safe_path, save_jsonl


# a query with two gold spans is saved to jsonl and loaded back exactly the same
def test_query_round_trip_keeps_all_gold_spans(tmp_path):
    q = Query(
        qid="t07_prose", topic_id="t07", evidence_type="prose", split="test",
        text="Πόσο ήταν το ρεύμα τον Μάρτιο;",
        gold=[
            GoldSpan(file_path=Path("bills/2024/march.pdf"), char_start=120, char_end=180),
            GoldSpan(file_path=Path("finance/bills.xlsx"), char_start=900, char_end=940),
        ],
        author="giorgos",
    )
    file = tmp_path / "queries.jsonl"

    save_jsonl([q], file)
    loaded = load_jsonl(Query, file)

    assert loaded == [q]
    assert len(loaded[0].gold) == 2
    # the nested spans and the paths come back as the right types, not as dicts and strings
    assert isinstance(loaded[0].gold[0], GoldSpan)
    assert isinstance(loaded[0].gold[0].file_path, Path)


# Document and Chunk keep all their fields after a save and a load
def test_document_and_chunk_round_trip(tmp_path):
    doc = Document(
        file_path=Path("notes/σημειώσεις.txt"), root_id="root_1", ext=".txt",
        raw_text="Γεια σου κόσμε", last_modified=1728384000.5, content_type="prose",
        parse_status="ok", sha256="abc",
    )
    chunk = Chunk(
        chunk_id="c1", file_path=Path("notes/σημειώσεις.txt"), char_start=0, char_end=4,
        text="Γεια", index_text="File: notes/σημειώσεις.txt\n\nΓεια",
        content_type="prose", chunk_strategy="narrative",
    )

    save_jsonl([doc], tmp_path / "docs.jsonl")
    save_jsonl([chunk], tmp_path / "chunks.jsonl")

    assert load_jsonl(Document, tmp_path / "docs.jsonl") == [doc]
    assert load_jsonl(Chunk, tmp_path / "chunks.jsonl") == [chunk]


# greek text is written as it is in the file, not as \u escapes
def test_saved_file_keeps_greek_readable(tmp_path):
    doc = Document(
        file_path=Path("a.txt"), root_id="root_1", ext=".txt", raw_text="Γεια",
        last_modified=0.0, content_type="prose", parse_status="ok", sha256="abc",
    )
    file = tmp_path / "docs.jsonl"

    save_jsonl([doc], file)

    assert "Γεια" in file.read_text(encoding="utf-8")


# a question with its language, its date and the text of the answer comes back the same,
# also when the answer has lines, quotes or greek
@pytest.mark.parametrize("answer", ["17:00", "Η θέρμανση\nανάβει στις 17:00", 'x = "a\\b"\r\n\ty', "a\u2028b\x85c"])
@pytest.mark.parametrize("language", ["en", "el", "greeklish"])
def test_new_query_fields_round_trip(tmp_path, answer, language):
    span = GoldSpan(Path("a.txt"), 5, 10, sha256="abc", text=answer)
    q = Query("q1", "t01", "prose", "", "when?", [span], "giorgos", language=language, created="2026-12-20")
    save_jsonl([q, q], tmp_path / "q.jsonl")
    assert load_jsonl(Query, tmp_path / "q.jsonl") == [q, q]


# every field has its own name in the file, so the answer is not mixed with the question
def test_new_query_fields_in_the_file(tmp_path):
    span = GoldSpan(Path("a.txt"), 5, 10, sha256="abc", text="the answer")
    q = Query("q1", "t01", "prose", "", "the question", [span], "giorgos", language="en", created="2026-12-20")
    save_jsonl([q], tmp_path / "q.jsonl")
    saved = json.loads((tmp_path / "q.jsonl").read_text(encoding="utf-8"))
    assert (saved["text"], saved["language"], saved["created"]) == ("the question", "en", "2026-12-20")
    assert saved["gold"][0] == {"file_path": "a.txt", "char_start": 5, "char_end": 10, "sha256": "abc", "text": "the answer"}


# a file saved before the new fields still loads, and the new fields are empty
def test_query_without_the_new_fields_loads(tmp_path):
    old = {"qid": "q1", "topic_id": "t01", "evidence_type": "prose", "split": "", "text": "when?",
           "gold": [{"file_path": "a.txt", "char_start": 5, "char_end": 10}], "author": "giorgos"}
    (tmp_path / "q.jsonl").write_text(json.dumps(old) + "\n", encoding="utf-8")
    q = load_jsonl(Query, tmp_path / "q.jsonl")[0]
    assert (q.language, q.created, q.gold[0].text, q.gold[0].sha256) == ("", "", "", "")


# --- safe_path: a stop in the middle never breaks the file that was there ---

def test_safe_path_replaces_the_file_at_the_end(tmp_path):
    path = tmp_path / "new" / "data.txt"
    for text in ("first", "second"):
        with safe_path(path) as temp:
            temp.write_text(text)
            assert not path.exists() or path.read_text() == "first"
        assert path.read_text() == text and [p.name for p in path.parent.iterdir()] == ["data.txt"]


@pytest.mark.parametrize("stop", [ValueError, KeyboardInterrupt])
def test_safe_path_keeps_the_old_file(tmp_path, stop):
    path = tmp_path / "data.txt"
    path.write_text("old")
    with pytest.raises(stop), safe_path(path) as temp:
        temp.write_text("half")
        raise stop
    assert path.read_text() == "old"


def test_save_jsonl_that_stops_keeps_the_old_file(tmp_path):
    span = GoldSpan(Path("a.txt"), 0, 4)
    save_jsonl([span], tmp_path / "a.jsonl")
    with pytest.raises(TypeError):
        save_jsonl([span, "not an object"], tmp_path / "a.jsonl")
    assert load_jsonl(GoldSpan, tmp_path / "a.jsonl") == [span]
