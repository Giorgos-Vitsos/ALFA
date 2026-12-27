"""The parts of alfa eval that need no yaml: the right chunks, the searches, the averages, the saved files.

answer_files(queries, documents) -> {qid: {"quality": ..., "file_type": ...}}
    quality     "clean" if at least one file with the answer has no quality_reasons, else "flagged"
    file_type   the extension of the files with the answer, "mixed" if they have more than one

grep_words(question) -> the words a person would give to grep: no small words that say nothing (in english, greek or greeklish), small letters, each one once
grep_rows(queries, documents) -> one line of the csv for each question
    the files with the most different words of the question first, then the ones with the most matches, then by name
    a word is found inside other words too, as grep does
"""
import csv
from dataclasses import replace
from pathlib import Path

import pytest

from rag_fs.config import Config, CorpusConfig, LLMConfig, RetrievalConfig, load_config
from rag_fs.eval.run import answer_files, evaluate, grep_rows, grep_words, right_chunks, save_run, summary
from rag_fs.models import Chunk, Document, GoldSpan, Hit, Query, RetrievalResult

TEXT = "The rent is 450 euro. The lease ends in June. The cat is called Moka."


def chunk(id, start, end, path="home.txt", text=None):
    text = TEXT[start:end] if text is None else text
    return Chunk(id, Path(path), start, end, text, text, "prose", "naive")


def doc(path="home.txt", text=TEXT):
    return Document(Path(path), "root_0", ".txt", text, 0.0, "prose", "ok", "sha")


def query(qid, answer, path="home.txt", kind="prose"):
    start = TEXT.index(answer)
    return Query(qid, "t" + qid, kind, "dev", f"question {qid}", [GoldSpan(Path(path), start, start + len(answer), answer, "sha")], "me")


CHUNKS = [chunk("rent", 0, 21), chunk("lease", 22, 45), chunk("cat", 46, 69), chunk("copy", 0, 21, "other.txt")]
DOCS = [doc(), doc("other.txt")]


# ---------- right_chunks ----------

def test_right_chunks_of_every_question():
    found = right_chunks([query("q1", "450 euro"), query("q2", "June")], CHUNKS, DOCS)
    assert found == {"q1": {"rent"}, "q2": {"lease"}}


def test_every_question_without_a_right_chunk_is_named():
    with pytest.raises(ValueError, match="q2.*q3") as e:
        right_chunks([query("q1", "450 euro"), query("q2", "June"), query("q3", "Moka")], CHUNKS[:1], DOCS)
    assert "q1" not in str(e.value)


# the places would point to other words
def test_chunks_of_an_older_text():
    old = [chunk("rent", 0, 21, text="The rent is 400 euro."), *CHUNKS[1:]]
    with pytest.raises(ValueError, match="home.txt.*run chunk"):
        right_chunks([query("q1", "450 euro")], old, DOCS)


# only the files of the answers matter here, the rest of the corpus is not read again
def test_other_files_are_not_checked():
    chunks = [*CHUNKS, chunk("x", 0, 5, "gone.txt", "hello")]
    assert right_chunks([query("q1", "450 euro")], chunks, DOCS) == {"q1": {"rent"}}


# ---------- answer_files ----------

def file(path, status="ok", text=TEXT):
    return replace(doc(path, text), ext=Path(path).suffix, parse_status=status)


def asked(qid, *paths):
    return replace(query(qid, "Moka"), gold=[query(qid, "Moka", path).gold[0] for path in paths])


FILES = [file("a.pdf"), file("b.pdf"), file("scan.pdf", "ocr"), file("photo.jpg", "ocr"), file("c.docx"),
         file("bad.txt", text=TEXT + " \ufffd\ufffd"), file("other.pdf", text=None)]


@pytest.mark.parametrize("paths, quality, file_type", [
    (["a.pdf"], "clean", ".pdf"),
    (["a.pdf", "b.pdf"], "clean", ".pdf"),
    (["scan.pdf"], "flagged", ".pdf"),
    (["bad.txt"], "flagged", ".txt"),                  # read without ocr, but with broken letters
    (["scan.pdf", "photo.jpg"], "flagged", "mixed"),
    (["scan.pdf", "c.docx"], "clean", "mixed"),        # the search can find the clean copy
    (["c.docx", "scan.pdf"], "clean", "mixed"),
    (["a.pdf", "scan.pdf"], "clean", ".pdf")])
def test_the_files_of_the_answer(paths, quality, file_type):
    assert answer_files([asked("q1", *paths)], FILES) == {"q1": {"quality": quality, "file_type": file_type}}


# other.pdf has no text: only the files of the answers are read, the corpus has thousands
def test_every_question_has_its_own_files():
    found = answer_files([asked("q1", "a.pdf"), asked("q2", "photo.jpg"), asked("q3", "a.pdf")], FILES)
    assert {qid: tuple(about.values()) for qid, about in found.items()} == {
        "q1": ("clean", ".pdf"), "q2": ("flagged", ".jpg"), "q3": ("clean", ".pdf")}


# ---------- evaluate ----------

class FakeRetriever:
    def __init__(self, order, calls, name):
        self.order, self.calls, self.name = order, calls, name

    def search(self, question, mode):
        self.calls.append((self.name, question, mode))
        hits = [Hit(id, Path("home.txt"), 1.0) for id in self.order]
        timings = {"bm25": 1.0, "total": 100.0 if len(self.calls) == 1 else 1.0}
        return RetrievalResult(question, mode, hits, hits, timings | ({"rerank": 1.0} if self.name else {}))


def run_two(progress=None):
    calls = []
    searches = [("bm25", FakeRetriever(["rent", "cat"], calls, "")), ("hybrid", FakeRetriever(["cat", "rent"], calls, "rerank"))]
    queries = [query("q1", "450 euro"), query("q2", "Moka", kind="lexical")]
    return evaluate(queries, {"q1": {"rent"}, "q2": {"cat"}}, searches, "naive", progress), calls


def test_one_row_for_every_question_and_way():
    rows, _ = run_two()
    assert [(r["qid"], r["mode"], r["rerank"], r["rr"]) for r in rows] == [
        ("q1", "bm25", 0, 1), ("q1", "hybrid", 1, 0.5), ("q2", "bm25", 0, 0.5), ("q2", "hybrid", 1, 1)]
    assert {r["chunk_strategy"] for r in rows} == {"naive"}


# the first search loads word lists and warms the models: its time must not be in the results
def test_the_first_search_of_every_way_is_not_counted():
    rows, calls = run_two()
    assert len(calls) == 6 and [(name, mode) for name, _, mode in calls[:2]] == [("", "bm25"), ("rerank", "hybrid")]
    assert [r["ms_total"] for r in rows] == [1.0] * 4


def test_progress():
    seen = []
    run_two(lambda done, total: seen.append((done, total)))
    assert seen == [(1, 2), (2, 2)]


# ---------- grep ----------

@pytest.mark.parametrize("question, words", [
    ("How much is the rent?", ["much", "rent"]),
    ("rent RENT Rent", ["rent"]),
    ("what does (foo_bar.py) do?", ["foo_bar.py"]),
    ("what's 256-bit?", ["what's", "256-bit"]),
    ("Πότε είναι η προθεσμία;", ["προθεσμία"]),
    ("Is it for the cat, or with us and not in this flat?", ["cat", "flat"]),
    ("pote einai i prothesmia kai ti prepei na kanw?", ["prothesmia", "prepei", "kanw"]),
    ("what is the mass of the two cars in town?", ["mass", "two", "cars", "town"]),     # small words only in greeklish
    ("mass", ["mass"]),
    ("einai san prothesmia kai ti kanw?", ["prothesmia", "kanw"]),     # san is also a common english word
    ("what is C?", ["c"]),
    ("what is it for?", []),
    ("the of a ?!", [])])
def test_the_words_for_grep(question, words):
    assert grep_words(question) == words


# the place of the right file, from its mrr: 1, 2, 3... and None when it is not there
def place(question, right, **texts):
    docs = [doc(f"{name}.txt", text) for name, text in texts.items()]
    asked = Query("q1", "t1", "prose", "dev", question, [GoldSpan(Path(f"{right}.txt"), 0, 1, "x", "sha")], "me")
    (line,) = grep_rows([asked], docs)
    return round(1 / line["file_rr"]) if line["file_rr"] else None


@pytest.mark.parametrize("right, expected", [("both", 1), ("many", 2), ("few", 3), ("none", None)])
def test_different_words_first_then_matches(right, expected):
    assert place("rent flat", right, few="the rent", many="rent rent rent rent", none="a cat", both="rent of the flat") == expected


# "in" is inside "deadline" and in every long text: it must not bring the long file first
@pytest.mark.parametrize("question, short, long", [
    ("What is the deadline for the project in CS-101?", "CS-101 project deadline: Friday", "this project is good for all in it. "),
    ("Πόσο είναι το ενοίκιο και πότε πληρώνεται;", "ενοίκιο 450", "πόσο καλό, πότε θα έρθεις; "),
    ("pote einai i prothesmia?", "prothesmia 12/5", "einai i ti kai pote ")])
def test_small_words_do_not_bring_long_files_first(question, short, long):
    assert place(question, "short", short=short, long=long * 40) == 1


def test_the_same_matches_go_by_name():
    assert place("rent", "b", c="rent", b="rent", a="rent") == 2


@pytest.mark.parametrize("question, text", [("RENT", "the rent"), ("rent", "THE RENT"), ("rent", "parents"), ("προθεσμία", "ΠΡΟΘΕΣΜΊΑ")])
def test_grep_finds_big_and_small_letters_and_parts_of_words(question, text):
    assert place(question, "a", a=text) == 1


# real grep does not know that these are the same
def test_grep_does_not_know_accents():
    assert place("προθεσμια", "a", a="η προθεσμία") is None


# a point is a point and not any letter
def test_grep_takes_the_words_as_they_are():
    assert place("a.c?", "a", a="abc") is None and place("a.c?", "a", a="see a.c") == 1


def test_a_question_with_only_stop_words_finds_nothing():
    assert place("what are the", "a", a="what are the") is None


def test_every_question_has_its_own_files_in_grep():
    queries = [replace(query("q1", "Moka"), text="moka"), replace(query("q2", "Moka", "other.txt"), text="electricity")]
    lines = grep_rows(queries, [doc(), doc("other.txt", "electricity"), doc("empty.txt", "")])
    assert [(r["qid"], r["mode"], r["rerank"], r["file_hit_1"], r["rr"]) for r in lines] == [("q1", "grep", 0, 1, None), ("q2", "grep", 0, 1, None)]


# ---------- summary ----------

def row(mode="bm25", rerank=0, recall=1, hit_1=0, hit_5=1, rr=0.5, ndcg=0.5, ms=10.0):
    return {"mode": mode, "rerank": rerank, "recall": recall, "hit_1": hit_1, "hit_5": hit_5, "rr": rr, "ndcg": ndcg, "ms_total": ms,
            "file_hit_1": hit_5, "file_hit_5": 1, "file_rr": ndcg}


def test_averages_by_hand():
    rows = [row(hit_1=1, rr=1, ndcg=1, ms=10.0), row(rr=0.5, ndcg=0.6, ms=20.0),
            row(hit_5=0, rr=0, ndcg=0, ms=30.0), row(recall=0, hit_5=0, rr=0, ndcg=0, ms=1000.0)]
    (line,) = summary(rows)
    assert (line["mode"], line["rerank"], line["questions"]) == ("bm25", 0, 4)
    assert (line["recall"], line["hit_1"], line["hit_5"]) == (0.75, 0.25, 0.5)
    assert line["mrr"] == pytest.approx(1.5 / 4) and line["ndcg"] == pytest.approx(0.4)
    assert line["mrr_found"] == pytest.approx(1.5 / 3)     # only the 3 that reached the pool
    assert line["ms"] == 25.0                              # the middle, one slow question does not move it


# where nothing was measured there is no average: not zero
def test_averages_of_grep():
    empty = dict.fromkeys(["recall", "hit_1", "hit_5", "rr", "ndcg", "ms_total"])
    grep = [row("grep") | empty | {"file_rr": rr, "file_hit_1": int(rr == 1)} for rr in (1, 0.5, 0, 0.5)]
    first, second = summary([row(ndcg=1), *grep])
    assert (first["file_hit_1"], first["file_hit_5"], first["file_mrr"], first["mrr"]) == (1, 1, 1, 0.5)
    assert (second["mode"], second["questions"]) == ("grep", 4)
    assert (second["file_hit_1"], second["file_hit_5"], second["file_mrr"]) == (0.25, 1, 0.5)
    assert {second[name] for name in ("recall", "hit_1", "hit_5", "mrr", "mrr_found", "ndcg", "ms")} == {None}


def test_nothing_reached_the_pool():
    (line,) = summary([row(recall=0, hit_5=0, rr=0, ndcg=0)])
    assert line["mrr_found"] is None and line["mrr"] == 0


def test_every_way_has_its_own_line_in_the_order_it_ran():
    rows = [row("hybrid"), row("hybrid", 1, rr=1), row("bm25"), row("hybrid"), row("hybrid", 1, rr=0), row("bm25")]
    lines = summary(rows)
    assert [(line["mode"], line["rerank"], line["questions"], line["mrr"]) for line in lines] == [
        ("hybrid", 0, 2, 0.5), ("hybrid", 1, 2, 0.5), ("bm25", 0, 2, 0.5)]


# ---------- save_run ----------

CONFIG = Config(seed=3, corpus=CorpusConfig(roots=[Path("/home/me/Έγγραφα")], ignore_dirs=["mine"]),
                retrieval=RetrievalConfig(pool_size=50, rerank=False),
                llm=LLMConfig(provider="server", base_url="http://localhost:1", model="m", api_key_env="KEY_NAME"))


def test_the_saved_yaml_gives_the_same_settings(tmp_path):
    save_run([row()], CONFIG, tmp_path / "new" / "results", "try", ["split dev", "two\nlines"])
    saved = tmp_path / "new" / "results" / "try.yaml"
    assert load_config(saved) == CONFIG
    text = saved.read_text(encoding="utf-8")
    assert text.startswith("# split dev\n# two lines\n") and "Έγγραφα" in text


def test_the_saved_yaml_of_the_defaults(tmp_path):
    save_run([row()], Config(), tmp_path, "try", [])
    assert load_config(tmp_path / "try.yaml") == Config()


# a key in the environment never reaches the file, only the name of the variable
def test_no_key_in_the_saved_yaml(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY_NAME", "very-secret")
    save_run([row()], CONFIG, tmp_path, "try", [])
    assert "very-secret" not in (tmp_path / "try.yaml").read_text(encoding="utf-8")


def test_the_csv(tmp_path):
    path = save_run([row(), row("dense", ms=None)], CONFIG, tmp_path, "try", [])
    assert path == tmp_path / "try.csv"
    with open(path, encoding="utf-8", newline="") as f:
        lines = list(csv.DictReader(f))
    assert list(lines[0]) == list(row()) and [line["ms_total"] for line in lines] == ["10.0", ""]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["try.csv", "try.yaml"]


def test_a_run_is_never_written_over(tmp_path):
    save_run([row()], CONFIG, tmp_path, "try", [])
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(FileExistsError):
        save_run([row("dense")], replace(CONFIG, seed=9), tmp_path, "try", [])
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
