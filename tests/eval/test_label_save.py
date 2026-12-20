# the questions are written by hand, so saving one must never lose the others
from pathlib import Path

import pytest

from rag_fs.eval.label import Match, load_queries, make_span, next_qid, save_queries
from rag_fs.models import Document, GoldSpan, Query


def query(qid, text="When does the heating turn on?", **fields):
    span = GoldSpan(Path("notes/a.txt"), 2, 10, text="ΘΕΡΜΑΝΣΗ", sha256="abc")
    return Query(qid, "t01", "prose", "", text, [span], "giorgos", **fields)


# the span keeps the file, the place, the hash and the real text of the answer
def test_make_span():
    doc = Document(Path("notes/a.txt"), "root_1", ".txt", "Η ΘΕΡΜΑΝΣΗ\nανάβει", 0.0, "prose", "ok", "abc")
    assert make_span(Match(doc, 2, 17)) == GoldSpan(
        file_path=Path("notes/a.txt"), char_start=2, char_end=17, text="ΘΕΡΜΑΝΣΗ\nανάβει", sha256="abc")


# a number is never given twice, also when a question was deleted or the order changed
@pytest.mark.parametrize("used, expected", [
    ([], "q001"),
    (["q001"], "q002"),
    (["q001", "q003"], "q004"),
    (["q003", "q001"], "q004"),
    (["q009"], "q010"),
    (["q099"], "q100"),
    (["q999", "q1000"], "q1001"),
])
def test_next_qid(used, expected):
    assert next_qid([query(qid) for qid in used]) == expected


def test_save_and_load(tmp_path):
    path = tmp_path / "queries.jsonl"
    queries = [query("q001", language="en", created="2026-12-20"), query("q002", "Πότε ανάβει η θέρμανση;", language="el")]
    save_queries(queries, path)
    assert load_queries(path) == queries
    save_queries(queries[1:], path)
    assert load_queries(path) == queries[1:]


# the first question: there is no file yet, and maybe no folder
@pytest.mark.parametrize("kind", [Path, str])
def test_the_first_question(tmp_path, kind):
    path = kind(tmp_path / "data" / "new" / "queries.jsonl")
    assert load_queries(path) == []
    save_queries([query("q001")], path)
    assert load_queries(path) == [query("q001")]


# if the save stops in the middle, the old file is still there, whole
def test_a_save_that_fails_keeps_the_old_file(tmp_path):
    path = tmp_path / "queries.jsonl"
    save_queries([query("q001"), query("q002")], path)
    before = path.read_bytes()
    with pytest.raises(TypeError):
        save_queries([query("q001"), query("q002", language=object())], path)
    assert path.read_bytes() == before


# a broken file is an error: if it looked empty, the next save would delete everything
@pytest.mark.parametrize("broken", ['{"qid": "q001", "topic', "hello", '{"qid": "q001"}'])
def test_a_broken_file_is_not_an_empty_file(tmp_path, broken):
    path = tmp_path / "queries.jsonl"
    path.write_text(broken, encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_queries(path)


# nothing else is left in the folder
def test_save_leaves_only_the_questions(tmp_path):
    for _ in range(2):
        save_queries([query("q001")], tmp_path / "queries.jsonl")
    assert [p.name for p in tmp_path.iterdir()] == ["queries.jsonl"]
