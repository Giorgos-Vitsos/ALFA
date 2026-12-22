# writing the evaluation questions: the user types, the question and the place of its answer are saved
import io
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from helpers.cli import cli, fails, run
from rag_fs.eval.label import EMPTY_FILE, load_queries, save_queries
from rag_fs.ingest.file_scanner import file_sha256
from rag_fs.models import Document, GoldSpan, Query, save_jsonl

NOTICE = "Κρύο. Η θέρμανση ανάβει στις 17:00. Τέλος."
NOTES = "notes\nthe Θέρμανση broke at 18:30 again\ndef heat_up(x):\n    return x"
MANY = "\n".join(f"line {i} with a pipe" for i in range(3))


def doc(path, text):
    return Document(Path(path), "root_1", Path(path).suffix, text, 0.0, "prose", "ok", f"sha of {path}")


DOCS = [doc("home/notice.pdf", NOTICE), doc("my_notes.txt", NOTES), doc("empty.pdf", "")]
DOCS += [doc(f"many/{i:02}.txt", MANY) for i in range(5)]
DOCS += [doc("Docs/Report.TXT", "The code is X-12 for the heating.")]
DOCS += [doc("photos/sum_even.png", ""), doc("photos/Λογική IMG_1.jpg", "  \n "), doc("photos/sum_even copy.png", "")]
DOCS += [replace(doc("old/empty_notes.txt", ""), sha256=EMPTY_FILE)]


@pytest.fixture
def labels(here):
    save_jsonl(DOCS, here / "documents.jsonl")
    yaml_file = here / "exp.yaml"
    yaml_file.write_text("ingest:\n  documents: documents.jsonl\neval:\n  queries: out/questions.jsonl\n", encoding="utf-8")
    return yaml_file


# what the user types, one line for every thing the program asks
def label(capsys, monkeypatch, yaml_file, *typed, author: str | None = "maria"):
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(line + "\n" for line in typed)))
    return run(capsys, "label", yaml_file, *(["--author", author] if author else [])).out


def saved(here):
    return load_queries(here / "out" / "questions.jsonl")


def answers(query):
    return [(g.file_path.as_posix(), g.text) for g in query.gold]


ASK = ["When does the heating turn on?", "1", "prose", "en"]
FIND = ["θερμανση", "1", "17:00", ""]


def test_label_one_question(labels, here, capsys, monkeypatch):
    out = label(capsys, monkeypatch, labels, *ASK, *FIND)
    start = NOTICE.index("17:00")
    assert saved(here) == [Query(
        qid="q001", topic_id="t01", evidence_type="prose", split="", text=ASK[0],
        gold=[GoldSpan(Path("home/notice.pdf"), start, start + 5, text="17:00", sha256="sha of home/notice.pdf")],
        author="maria", language="en", created=date.today().isoformat())]
    assert "q001" in out and "home/notice.pdf" in out and "my_notes.txt" in out and "<<<θέρμανση>>>" in out


# enter alone takes the whole sentence, and the user sees what was taken
def test_label_whole_sentence(labels, here, capsys, monkeypatch):
    out = label(capsys, monkeypatch, labels, *ASK, "θερμανση", "1", "", "")
    assert answers(saved(here)[0]) == [("home/notice.pdf", "Η θέρμανση ανάβει στις 17:00.")]
    assert out.count("Η θέρμανση ανάβει στις 17:00.") >= 1


# more than one place can have the answer, the same place counts once
def test_label_more_answers(labels, here, capsys, monkeypatch):
    label(capsys, monkeypatch, labels, *ASK, "θερμανση", "1", "17:00", "θερμανση", "2", "18:30",
          "θερμανση", "1", "17:00", "")
    assert answers(saved(here)[0]) == [("home/notice.pdf", "17:00"), ("my_notes.txt", "18:30")]


# after the first, the topic is the last one unless the user types another, so three questions of a topic are easy
def test_label_topics(labels, here, capsys, monkeypatch):
    typed = []
    for topic in ["", "", "new", "t7", "", "new", "12", "T03", "new", "3"]:
        typed += ["a question?", topic, "prose", "en", *FIND]
    label(capsys, monkeypatch, labels, *typed)
    assert [q.topic_id for q in saved(here)] == ["t01", "t01", "t02", "t07", "t07", "t08", "t12", "t03", "t13", "t03"]
    assert [q.qid for q in saved(here)] == [f"q{i:03}" for i in range(1, 11)]
    label(capsys, monkeypatch, labels, "a question?", "", "prose", "en", *FIND)
    assert saved(here)[-1].topic_id == "t03"


# a wrong answer is asked again, it does not stop the program or get saved
@pytest.mark.parametrize("typed", [
    ["", "  ", *ASK, *FIND],
    [ASK[0], "heating", "0", "-1", "t", "1", "prose", "en", *FIND],
    [*ASK[:2], "", "poem", "st", "pr", "en", *FIND],
    [*ASK[:3], "e", "greek", "en", *FIND],
    [*ASK, "", "zzzz", "θερμανση", "0", "99", "x", "-1", "1", "17:00", ""],
    [*ASK, "zzzz", "θερμανση", "", "θερμανση", "1", "19:45", "17:00", ""],
    ["  When does   the heating turn on?  ", "1", "PROSE", " En ", *FIND],
])
def test_label_asks_again(labels, here, capsys, monkeypatch, typed):
    label(capsys, monkeypatch, labels, *typed)
    query, = saved(here)
    assert (query.text, query.topic_id, query.evidence_type, query.language) == (ASK[0], "t01", "prose", "en")
    assert answers(query) == [("home/notice.pdf", "17:00")]


# the first letters of the type are enough, when only one type starts with them
@pytest.mark.parametrize("typed, expected", [
    (["p"], "prose"), (["l"], "lexical"), (["s", "st", "", "sta"], "standalone"), (["s", "str"], "structured"),
])
def test_label_type(labels, here, capsys, monkeypatch, typed, expected):
    terms = ["heating"] if expected == "lexical" else []
    find = ["heat_up", "1", "", ""] if not terms else ["the heating", "1", "", ""]
    label(capsys, monkeypatch, labels, ASK[0], "1", *typed, "en", *terms, *find)
    assert saved(here)[0].evidence_type == expected


# enter for the language: greek letters are greek, the rest english (greeklish must be typed)
@pytest.mark.parametrize("question, typed, expected", [
    ("When?", "", "en"), ("Πότε ανάβει;", "", "el"), ("ΠΟΤΕ;", "", "el"), ("What is θέρμανση?", "en", "en"),
    ("pote anavei?", "greeklish", "greeklish"), ("pote anavei?", "", "en"),
])
def test_label_language(labels, here, capsys, monkeypatch, question, typed, expected):
    label(capsys, monkeypatch, labels, question, "1", "prose", typed, *FIND)
    assert saved(here)[0].language == expected


# a lexical question has its word, and the answer or the path of its file must have it too
LINE = ["heat_up", "1", "", ""]


@pytest.mark.parametrize("question, terms, find, expected", [
    ("What does heat_up take?", ["heat_up"], LINE, ("heat_up", "content")),
    ("What does HEAT_UP take?", ["HEAT_UP"], LINE, ("HEAT_UP", "content")),
    ("What broke in my_notes.txt?", ["My_Notes.txt"], ["broke", "1", "", ""], ("My_Notes.txt", "path")),
    ("What is in the home folder?", ["home"], ["θερμανση", "1", "", ""], ("home", "path")),
    ("What is the code in report.txt?", ["report.txt"], ["x-12", "1", "", ""], ("report.txt", "path")),
    ("What is in notes?", ["notes"], ["notes", "1", "", ""], ("notes", "both")),
    ("What does heat_up take?", ["", "cool_down", "heat_up"], LINE, ("heat_up", "content")),
    ("What does heat_up give?", ["heat_up"], ["return x", "1", "", "", *LINE], ("heat_up", "content")),
])
def test_label_key_term(labels, here, capsys, monkeypatch, question, terms, find, expected):
    label(capsys, monkeypatch, labels, question, "1", "lexical", "en", *terms, *find)
    query, = saved(here)
    assert (query.key_term, query.key_term_loc) == expected
    assert len(query.gold) == 1  # an answer without the word is not kept


# only lexical questions are asked for a word
def test_label_no_key_term(labels, here, capsys, monkeypatch):
    for kind in ["prose", "structured", "standalone"]:
        label(capsys, monkeypatch, labels, ASK[0], "1", kind, "en", *FIND)
    assert [(q.evidence_type, q.key_term) for q in saved(here)] == [
        ("prose", None), ("structured", None), ("standalone", None)]


# ten results at a time; the numbers go on, and the ones shown before can still be taken
def test_label_more_results(labels, here, capsys, monkeypatch):
    out = label(capsys, monkeypatch, labels, *ASK, "pipe", "11", "m", "m", "15", "", "pipe", "m", "2", "", "")
    assert answers(saved(here)[0]) == [("many/04.txt", "line 2 with a pipe"), ("many/00.txt", "line 1 with a pipe")]
    first = out[:out.index("many/04.txt")]
    assert first.count("<<<pipe>>>") == 12
    assert "no more" in out


# /back forgets this question only, ctrl+d stops and what was saved stays
@pytest.mark.parametrize("steps", range(1, len(ASK + FIND)))
def test_label_back_and_stop(labels, here, capsys, monkeypatch, steps):
    half = (["the wrong question", *ASK[1:]] + FIND)[:steps]
    label(capsys, monkeypatch, labels, *ASK, *FIND, *half, "/back", *ASK, *FIND, *half)
    assert [(q.qid, q.text) for q in saved(here)] == [("q001", ASK[0]), ("q002", ASK[0])]


# every question is saved at once, not at the end
def test_label_saves_each_question(labels, here, capsys, monkeypatch):
    seen = []

    class Keyboard(io.StringIO):
        def readline(self, *args):
            seen.append(len(saved(here)))
            return super().readline(*args)
    monkeypatch.setattr("sys.stdin", Keyboard("\n".join([*ASK, *FIND, *ASK, *FIND]) + "\n"))
    cli("label", labels, "--author", "maria")
    assert seen == [0] * 8 + [1] * 8 + [2]


# without --author: asked once, then the one of the last question is the default
def test_label_author(labels, here, capsys, monkeypatch):
    label(capsys, monkeypatch, labels, "", "nikos", *ASK, *FIND, *ASK, *FIND, author=None)
    label(capsys, monkeypatch, labels, "", *ASK, *FIND, author=None)
    label(capsys, monkeypatch, labels, "eleni", *ASK, *FIND, author=None)
    assert [q.author for q in saved(here)] == ["nikos", "nikos", "nikos", "eleni"]


def test_label_no_documents(here, capsys):
    (here / "exp.yaml").write_text("ingest:\n  documents: none.jsonl\n", encoding="utf-8")
    assert "ingest" in fails(capsys, "label", here / "exp.yaml")


# a file without text is found by its name, and the whole file is the answer
def whole(path):
    return GoldSpan(Path(path), 0, 0, text="", sha256=f"sha of {path}")


@pytest.mark.parametrize("search", ["file: sum_even", "File:SUM_EVEN", "file:  photos\\sum_even.png", "FILE: photos/sum"])
def test_label_whole_file(labels, here, capsys, monkeypatch, search):
    out = label(capsys, monkeypatch, labels, "Where is the sum exercise?", "1", "prose", "en", search, "1", "")
    assert saved(here)[0].gold == [whole("photos/sum_even.png")]
    assert "photos/sum_even.png" in out and "no text" in out
    assert ("photos/sum_even copy.png" in out) == (".png" not in search)


@pytest.mark.parametrize("search, shown", [("file: λογικη", "photos/Λογική IMG_1.jpg"), ("file: img_1", "photos/Λογική IMG_1.jpg")])
def test_label_whole_file_greek_name(labels, here, capsys, monkeypatch, search, shown):
    label(capsys, monkeypatch, labels, *ASK, search, "1", "")
    assert saved(here)[0].gold == [whole(shown)]


# a file with text is shown by its name too, but its answer is a part of its text; an empty file is no answer
@pytest.mark.parametrize("refused", [["file: notice", "1"], ["file: empty_notes", "1"], ["file: zzzz"], ["file:"]])
def test_label_whole_file_refused(labels, here, capsys, monkeypatch, refused):
    out = label(capsys, monkeypatch, labels, *ASK, *refused, *FIND)
    assert answers(saved(here)[0]) == [("home/notice.pdf", "17:00")]
    assert "(42 characters)" in out or refused[0] != "file: notice"


# the empty file is known by the real sha256 of 0 bytes, as ingest makes it
def test_empty_file_sha(here):
    (here / "nothing.txt").write_bytes(b"")
    assert EMPTY_FILE == file_sha256(here / "nothing.txt")


# a name and a text answer can be together, and the same file counts once
def test_label_whole_file_and_text(labels, here, capsys, monkeypatch):
    label(capsys, monkeypatch, labels, *ASK, "file: sum_even", "2", "θερμανση", "1", "17:00", "file: sum_even", "2", "")
    assert saved(here)[0].gold[0] == whole("photos/sum_even copy.png") and len(saved(here)[0].gold) == 2


# a lexical question can have its word only in the name of the file
def test_label_whole_file_key_term(labels, here, capsys, monkeypatch):
    label(capsys, monkeypatch, labels, "Where is sum_even?", "1", "lexical", "en", "sum_even", "file: sum_even", "1", "")
    query, = saved(here)
    assert (query.key_term, query.key_term_loc, query.gold) == ("sum_even", "path", [whole("photos/sum_even.png")])


# --- looking at the questions that are written ---

def query(qid, topic="t01", kind="prose", language="en", path="home/notice.pdf", text=NOTICE, start=0, end=5, **gold):
    span = GoldSpan(Path(path), start, end, **{"text": text[start:end], "sha256": f"sha of {path}", **gold})
    return Query(qid, topic, kind, "", f"question {qid}", [span], "maria", language)


def written(here, *queries):
    save_queries(list(queries), here / "out" / "questions.jsonl")
    return file_sha256(here / "out" / "questions.jsonl")


def test_label_list(labels, here, capsys):
    before = written(here, query("q001"), query("q002", kind="lexical"), query("q003", kind="structured", language="el"),
                     query("q004", "t02"), query("q005", "t02", "standalone"))
    out = run(capsys, "label", labels, "--list").out
    lines = out.splitlines()
    assert [line.split()[0] for line in lines[:5]] == ["q001", "q002", "q003", "q004", "q005"]
    assert "question q004" in lines[3] and "t02" in lines[3] and "prose" in lines[3]
    assert "5 questions, 2 topics" in out
    assert "prose 2" in out and "lexical 1" in out and "en 4" in out and "el 1" in out
    missing = [line for line in lines if "missing" in line]
    assert len(missing) == 1 and "t02" in missing[0] and "lexical, structured" in missing[0]
    assert file_sha256(here / "out" / "questions.jsonl") == before


def test_label_check_all_right(labels, here, capsys):
    before = written(here, query("q001"), query("q002", path="my_notes.txt", text=NOTES, end=len(NOTES)),
                     replace(query("q003", kind="lexical"), key_term="notice", key_term_loc="path"),
                     query("q004", path="photos/sum_even.png", text="", end=0),
                     query("q005", path="photos/Λογική IMG_1.jpg", text="", end=0))
    assert "5 questions" in run(capsys, "label", labels, "--check").out
    assert file_sha256(here / "out" / "questions.jsonl") == before


@pytest.mark.parametrize("bad, words", [
    (query("q002", text="another"), "text"),
    (query("q002", sha256="other"), "changed"),
    (query("q002", path="gone.txt"), "gone.txt"),
    (query("q002", end=len(NOTICE) + 1), "outside"),
    (query("q002", start=-5, end=-1), "outside"),
    (query("q002", start=5, end=5), "outside"),
    (query("q002", start=0, end=0), "has text"),
    (query("q002", path="photos/sum_even.png", text="", start=0, end=0, sha256="other"), "changed"),
    (replace(query("q002"), gold=[replace(whole("photos/sum_even.png"), text="x")]), "outside"),
    (query("q002", path="photos/sum_even.png", text="", start=0, end=1), "outside"),
    (query("q002", path="old/empty_notes.txt", text="", start=0, end=0, sha256=EMPTY_FILE), "empty"),
    (query("q001"), "q001"),
    (Query("q002", "t01", "prose", "", "question", [], "maria"), "no answer"),
    (replace(query("q002", kind="lexical"), key_term="heating", key_term_loc="content"), "heating"),
    (replace(query("q002", kind="lexical"), key_term="notice", key_term_loc="content"), "notice"),
    (query("q002", kind="lexical"), "key term"),
])
def test_label_check_finds(labels, here, capsys, bad, words):
    written(here, query("q001"), bad)
    with pytest.raises(SystemExit) as e:
        cli("label", labels, "--check")
    out = capsys.readouterr().out
    assert e.value.code == 1
    problem, = [line for line in out.splitlines() if line.startswith("q00")]
    assert problem.startswith(bad.qid) and words in problem


def test_label_delete(labels, here, capsys, monkeypatch):
    written(here, query("q001"), query("q002"), query("q003"))
    assert "question q002" in run(capsys, "label", labels, "--delete", "q002").out
    assert [q.qid for q in saved(here)] == ["q001", "q003"]
    before = file_sha256(here / "out" / "questions.jsonl")
    assert "q009" in fails(capsys, "label", labels, "--delete", "q009")
    assert file_sha256(here / "out" / "questions.jsonl") == before
    label(capsys, monkeypatch, labels, *ASK, *FIND)
    assert [q.qid for q in saved(here)] == ["q001", "q003", "q004"]


@pytest.mark.parametrize("option", ["--list", "--check"])
def test_label_nothing_written_yet(labels, here, capsys, option):
    assert "0 questions" in run(capsys, "label", labels, option).out
    assert not (here / "out").exists()


def test_label_one_option_at_a_time(labels, capsys):
    assert "--check" in fails(capsys, "label", labels, "--list", "--check")
    assert "--split" in fails(capsys, "label", labels, "--list", "--split")


# --- dev and test ---

def many_topics(count):
    return [query(f"q{3 * i + j:03d}", f"t{i + 1:02d}") for i in range(count) for j in (1, 2, 3)]


def test_label_split(labels, here, capsys):
    written(here, *many_topics(8))
    out = run(capsys, "label", labels, "--split").out
    assert "dev: 2 topics, 6 questions" in out and "test: 6 topics, 18 questions" in out
    queries = saved(here)
    assert [replace(q, split="") for q in queries] == many_topics(8)
    assert [q.split for q in queries].count("dev") == 6
    before = file_sha256(here / "out" / "questions.jsonl")
    assert run(capsys, "label", labels, "--split").out == out  # a second time it changes nothing
    assert file_sha256(here / "out" / "questions.jsonl") == before


def test_label_split_uses_the_seed_of_the_yaml(labels, here, capsys):
    text = labels.read_text(encoding="utf-8")
    found = set()
    for seed in range(10):
        written(here, *many_topics(8))
        labels.write_text(f"seed: {seed}\n{text}", encoding="utf-8")
        run(capsys, "label", labels, "--split")
        found.add(tuple(q.split for q in saved(here)))
    assert len(found) > 1


def test_label_split_does_not_need_the_documents(labels, here, capsys):
    written(here, *many_topics(4))
    (here / "documents.jsonl").unlink()
    assert "dev: 1 topics, 3 questions" in run(capsys, "label", labels, "--split").out


def test_label_split_without_questions(labels, here, capsys):
    assert "no questions" in fails(capsys, "label", labels, "--split")
    assert not (here / "out").exists()
