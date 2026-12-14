# search without a question: the index loads once and the questions come from the keyboard (D135)
import io
import re

import pytest

import rag_fs.cli
from helpers.cli import (
    SAME_WORDS, WORDS, answers, ask, bm25_setup, chunks_file, cli, fails, index_file, results, run, search,
)
from rag_fs.index.store import SearchIndex

THESIS, CODE, NOTES, MONEY = [c.chunk_id for c in WORDS]


def count_calls(monkeypatch, where, name):
    calls, real = [], getattr(where, name)

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)
    monkeypatch.setattr(where, name, counted)
    return calls


def test_ask_same_as_search(indexed, capsys, monkeypatch):
    questions = ["retriever", "ptyxiakh", "the rent of budget_2024.xlsx", "retriever"]
    expected = [results(search(capsys, indexed, q)) for q in questions]
    out = ask(capsys, monkeypatch, indexed, "".join(q + "\n" for q in questions))
    assert answers(out) == expected


def test_ask_loads_once(indexed, capsys, monkeypatch):
    calls = count_calls(monkeypatch, SearchIndex, "load")
    out = ask(capsys, monkeypatch, indexed, "retriever\nrent\nretriever\n")
    assert len(calls) == 1 and len(answers(out)) == 3


def test_ask_times(indexed, capsys, monkeypatch):
    out = ask(capsys, monkeypatch, indexed, "retriever\nrent\nzzzzzz\n")
    assert len(re.findall(r"load \d+ ms", out)) == 1
    assert len(re.findall(r"search \d+\.\d ms", out)) == 3


# the wait for the load comes before the first question, not after it
def test_ask_loads_before_the_first_question(indexed, capsys, monkeypatch):
    calls = count_calls(monkeypatch, SearchIndex, "load")
    seen = []

    class Keyboard(io.StringIO):
        def readline(self, *args):
            seen.append(len(calls))
            return super().readline(*args)
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    cli("search", indexed)
    assert seen and set(seen) == {1}


def test_ask_n(here, capsys, monkeypatch):
    yaml_file = bm25_setup(here, SAME_WORDS[:30])
    run(capsys, "index", yaml_file)
    assert [len(a) for a in answers(ask(capsys, monkeypatch, yaml_file, "same\nwords\n"))] == [5, 5]
    assert [len(a) for a in answers(ask(capsys, monkeypatch, yaml_file, "same\nwords\n", "-n", "3"))] == [3, 3]


# --text reads the chunks, which is slow: once, for all the questions
def test_ask_text(indexed, capsys, monkeypatch):
    calls = count_calls(monkeypatch, rag_fs.cli, "load_jsonl")
    out = ask(capsys, monkeypatch, indexed, "πτυχιακή\nrent\n", "--text")
    assert out.index(THESIS) < out.index(WORDS[0].index_text) < out.index(MONEY) < out.index(WORDS[3].index_text)
    assert len(calls) == 1
    out = ask(capsys, monkeypatch, indexed, "πτυχιακή\nrent\n")
    assert WORDS[0].index_text not in out and len(calls) == 1


# a question that finds nothing does not stop the next one
def test_ask_no_results(indexed, capsys, monkeypatch):
    out = ask(capsys, monkeypatch, indexed, "zzzzzz\n!!!\nretriever\n")
    assert out.lower().count("no results") == 2 and len(answers(out)) == 1


# enter alone is not a question and not the end
@pytest.mark.parametrize("empty", ["\n", "   \n", "\t\n \n\n"])
def test_ask_empty_line(indexed, here, capsys, monkeypatch, empty):
    out = ask(capsys, monkeypatch, indexed, "retriever\n" + empty + "rent\n" + empty)
    assert len(answers(out)) == 2 and "no results" not in out.lower()
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "retriever\nrent\n"


# ctrl+d at once: nothing asked, nothing in the list
def test_ask_nothing(indexed, here, capsys, monkeypatch):
    assert answers(ask(capsys, monkeypatch, indexed, "")) == []
    assert not (here / "data").exists()


# ctrl+d in the middle of a line
def test_ask_last_line_without_enter(indexed, capsys, monkeypatch):
    assert len(answers(ask(capsys, monkeypatch, indexed, "rent\nretriever"))) == 2


# ctrl+c is a normal end too: no traceback, and what was asked is in the list
def test_ask_ctrl_c(indexed, here, capsys, monkeypatch):
    class Keyboard(io.StringIO):
        def readline(self, *args):
            line = super().readline(*args)
            if not line:
                raise KeyboardInterrupt
            return line
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    assert len(answers(run(capsys, "search", indexed).out)) == 1
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "retriever\n"


def test_ask_log(indexed, here, capsys, monkeypatch):
    ask(capsys, monkeypatch, indexed, "  retriever\t notes \nΠού είναι η πτυχιακή;\nzzzzzz\nzzzzzz\n")
    log = here / "data" / "queries.txt"
    assert log.read_text(encoding="utf-8") == "retriever notes\nΠού είναι η πτυχιακή;\nzzzzzz\nzzzzzz\n"


# each question is saved when it is asked, so a crash later does not lose it
def test_ask_log_at_once(indexed, here, monkeypatch):
    log, seen = here / "data" / "queries.txt", []

    class Keyboard(io.StringIO):
        def readline(self, *args):
            seen.append(log.read_text(encoding="utf-8") if log.exists() else "")
            return super().readline(*args)
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\nrent\n"))
    cli("search", indexed)
    assert seen == ["", "retriever\n", "retriever\nrent\n"]


# one question in the command: it answers and stops, the keyboard is not read
def test_one_question_does_not_ask(indexed, capsys, monkeypatch):
    out = ask(capsys, monkeypatch, indexed, "rent\nrent\n", "retriever")
    assert len(answers(out)) == 1 and MONEY not in out


# what stops a search stops it before any question is read
@pytest.mark.parametrize("wrong", ["n", "index", "chunks"])
def test_ask_errors(indexed, here, capsys, monkeypatch, wrong):
    class Keyboard(io.StringIO):
        def readline(self, *args):
            raise AssertionError("asked a question")
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    if wrong == "index":
        index_file(here).unlink()
    if wrong == "chunks":
        chunks_file(here).unlink()
    fails(capsys, "search", indexed, *(["-n", "0"] if wrong == "n" else []))
    assert not (here / "data").exists()
