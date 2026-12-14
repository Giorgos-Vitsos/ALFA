# the search command with BM25 (D132, D134): what it prints, its errors, and the list of the questions asked
import re

import pytest

from helpers.chunks import file_chunk
from helpers.cli import (
    SAME_WORDS, WORDS, answers, ask, bm25_setup, chunks_file, cli, fails, index_file, results, run, search,
    with_retrieval,
)
from rag_fs.config import Config
from rag_fs.index.store import SearchIndex

THESIS, CODE, NOTES, MONEY = [c.chunk_id for c in WORDS]


# --- rag-fs search ---

# position, score and chunk, the best first, as SearchIndex gives them
def test_search_prints(indexed, capsys):
    out = search(capsys, indexed, "retriever")
    expected = SearchIndex.build(WORDS).search("retriever")
    assert [r[0] for r in results(out)] == [1, 2]
    assert [r[2] for r in results(out)] == [CODE, NOTES] == [h[0] for h in expected]
    assert [r[1] for r in results(out)] == [pytest.approx(h[1], abs=0.001) for h in expected]


def test_search_prints_the_times(indexed, capsys):
    assert len(re.findall(r"\d ?ms", search(capsys, indexed, "retriever"))) == 2


@pytest.mark.parametrize("question,first", [("ptyxiakh", THESIS), ("πτυχιακι", THESIS), ("retreiver", CODE),
                                            ("budget_2024.xlsx", MONEY)])
def test_search_greeklish_and_typos(indexed, capsys, question, first):
    assert results(search(capsys, indexed, question))[0][2] == first


# many words, with or without quotes
def test_search_without_quotes(indexed, capsys):
    quoted = results(search(capsys, indexed, "retriever rent πτυχιακή"))
    assert len(quoted) == 4
    assert results(search(capsys, indexed, "retriever", "rent", "πτυχιακή")) == quoted


def test_search_n(here, capsys):
    yaml_file = bm25_setup(here, SAME_WORDS[:30])
    run(capsys, "index", yaml_file)
    assert len(results(search(capsys, yaml_file, "same"))) == Config().retrieval.top_k == 5
    assert [r[2] for r in results(search(capsys, yaml_file, "same", "-n", "3"))] == ["c00", "c01", "c02"]
    out = run(capsys, "search", "-n", "20", yaml_file, "same").out      # not between the yaml and the question: argparse takes the question as empty
    assert len(results(out)) == 20
    assert len(results(search(capsys, yaml_file, "same", "-n", "500"))) == 30


# without -n the yaml decides, with -n the command does (smaller or larger than the yaml)
@pytest.mark.parametrize("top_k,more,count", [(2, [], 2), (12, [], 12), (40, [], 40), (2, ["-n", "7"], 7), (12, ["-n", "1"], 1)])
def test_search_top_k_of_the_yaml(here, capsys, monkeypatch, top_k, more, count):
    yaml_file = bm25_setup(here, SAME_WORDS)
    with_retrieval(yaml_file, f"top_k: {top_k}")
    run(capsys, "index", yaml_file)
    assert len(results(search(capsys, yaml_file, "same", *more))) == count
    assert [len(a) for a in answers(ask(capsys, monkeypatch, yaml_file, "same\nwords\n", *more))] == [count, count]


# a wrong number in the yaml names the setting, not -n that the user never typed
@pytest.mark.parametrize("top_k", ["0", "-3", "2.5", "many", "true", "null"])
def test_search_wrong_top_k_in_the_yaml(indexed, capsys, top_k):
    error = fails(capsys, "search", with_retrieval(indexed, f"top_k: {top_k}"), "retriever")
    assert "top_k" in error and "-n" not in error.split("error:")[-1]


@pytest.mark.parametrize("question", ["zzzzzz", "!!!", "the"])
def test_search_no_results(indexed, capsys, question):
    out = search(capsys, indexed, question)
    assert results(out) == [] and "no results" in out.lower()


# --text: under each result its text; without it only the ids
def test_search_text(indexed, capsys):
    out = search(capsys, indexed, "retriever", "--text")
    assert out.index(CODE) < out.index(WORDS[1].index_text) < out.index(NOTES) < out.index(WORDS[2].index_text)
    assert "πτυχιακή" not in out
    plain = search(capsys, indexed, "retriever")
    assert WORDS[1].index_text not in plain


def test_search_text_is_index_text(here, capsys):
    yaml_file = bm25_setup(here, [file_chunk("a", "kiwi", "a.txt")])
    run(capsys, "index", yaml_file)
    assert "File: a.txt\n\nkiwi" in search(capsys, yaml_file, "kiwi", "--text")


# a search loads the index, it does not build it
def test_search_does_not_build(indexed, capsys, monkeypatch):
    def no(*args, **kwargs):
        raise AssertionError("built again")
    monkeypatch.setattr(SearchIndex, "build", no)
    assert results(search(capsys, indexed, "retriever")) != []


# --- what stops a search, with a message that says what to do ---

def test_search_no_index(here, capsys):
    assert "run index" in fails(capsys, "search", bm25_setup(here), "retriever")


def test_search_no_chunks_file(indexed, here, capsys):
    chunks_file(here).unlink()
    assert "run chunk" in fails(capsys, "search", indexed, "retriever")


# the chunks changed after the index was built: even one letter
def test_search_old_index(indexed, here, capsys):
    text = chunks_file(here).read_text(encoding="utf-8")
    chunks_file(here).write_text(text.replace("rent", "Rent"), encoding="utf-8")
    assert "run index" in fails(capsys, "search", indexed, "retriever")
    run(capsys, "index", indexed)
    assert results(search(capsys, indexed, "retriever")) != []


def test_search_damaged_index(indexed, here, capsys):
    index_file(here).write_bytes(b"hello")
    assert "run index" in fails(capsys, "search", indexed, "retriever")


@pytest.mark.parametrize("n", ["0", "-1", "x"])
def test_search_wrong_n(indexed, capsys, n):
    fails(capsys, "search", indexed, "retriever", "-n", n)


# an empty question is a mistake; no question at all means the questions come from the keyboard (below)
@pytest.mark.parametrize("question", [[""], ["  "], ["", " "]])
def test_search_empty_question(indexed, here, capsys, question):
    fails(capsys, "search", indexed, *question)
    assert not (here / "data").exists()


# --- the list of the questions asked (D101): they must not be used in the evaluation ---

def test_log(indexed, here, capsys):
    for question in ["retriever", "Πού είναι η πτυχιακή;", "zzzzzz"]:      # also the ones that find nothing
        cli("search", indexed, question)
    log = here / "data" / "queries.txt"
    assert log.read_text(encoding="utf-8") == "retriever\nΠού είναι η πτυχιακή;\nzzzzzz\n"


def test_log_words_without_quotes(indexed, here):
    cli("search", indexed, "my", "retriever", "-n", "3")
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "my retriever\n"


# one question is one line
def test_log_one_line(indexed, here):
    cli("search", indexed, " my\nretriever\t notes ")
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "my retriever notes\n"


# it goes where the yaml says, after what is already there, and ~ is the home folder
def test_log_path(here, monkeypatch):
    monkeypatch.setenv("HOME", str(here / "home"))
    old = here / "home" / "scratch" / "q.txt"
    old.parent.mkdir(parents=True)
    old.write_text("παλιά ερώτηση\n", encoding="utf-8")
    yaml_file = bm25_setup(here, index_more="  query_log: ~/scratch/q.txt\n")
    cli("index", yaml_file)
    cli("search", yaml_file, "retriever")
    assert old.read_text(encoding="utf-8") == "παλιά ερώτηση\nretriever\n"
    assert not (here / "data").exists() and not (here / "~").exists()


def test_log_off(here):
    yaml_file = bm25_setup(here, index_more="  query_log: \"\"\n")
    cli("index", yaml_file)
    before = sorted(here.rglob("*"))
    cli("search", yaml_file, "retriever")
    assert sorted(here.rglob("*")) == before


# a search that did not run is not in the list
def test_log_not_on_error(indexed, here, capsys):
    fails(capsys, "search", indexed, "retriever", "-n", "0")
    index_file(here).unlink()
    fails(capsys, "search", indexed, "retriever")
    assert not (here / "data").exists()
