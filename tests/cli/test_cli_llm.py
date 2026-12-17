# alfa ask (D121, D163): the answer of the LLM from the best parts of the files, and under it the sources
import io
import json
import socket

import pytest

from helpers.chunks import document
from helpers.cli import WORDS, bm25_setup, cli, fails, run
from helpers.llm_server import answer_lines
from rag_fs.generate.prompt import RULES
from rag_fs.models import save_jsonl

THESIS, CODE, NOTES, MONEY = WORDS
DOCUMENTS = [document(c.text, c.file_path.as_posix()) for c in WORDS]  # each file has the text of its chunk


# a yaml of BM25 with the documents of the files, and an llm if a server is given
def llm_setup(here, server=None, documents=DOCUMENTS, more=""):
    yaml_file = bm25_setup(here, index_more=f"  query_log: \"{(here / 'log' / 'q.txt').as_posix()}\"\n")
    path = here / "out" / "docs" / "documents.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(documents, path)
    text = yaml_file.read_text(encoding="utf-8").replace("ingest:\n", f"ingest:\n  documents: \"{path.as_posix()}\"\n")
    if server is not None:
        text += f"llm:\n  provider: server\n  base_url: {server.url}\n  model: small-model\n  timeout: 5\n{more}"
    yaml_file.write_text(text, encoding="utf-8")
    run_index(yaml_file)
    return yaml_file


def run_index(yaml_file):
    cli("index", yaml_file)


def ask(capsys, yaml_file, *question):
    capsys.readouterr()  # forget what index printed
    return run(capsys, "ask", yaml_file, *question)


# the lines after "Sources:" that name a source
def sources(out):
    shown = out.split("Sources:\n", 1)[1].splitlines()
    return [line for line in shown if line.startswith("[")]


# ---------- a normal question ----------

def test_answer_and_then_the_sources(here, capsys, llm_server):
    llm_server.lines = answer_lines("Ο retriever ", "βρίσκει chunks [1].")
    out = ask(capsys, llm_setup(here, llm_server), "retriever").out
    assert out.startswith("Ο retriever βρίσκει chunks [1].\n")
    assert sources(out) == ["[1] src/retriever.py", "[2] my notes.txt  (not cited)"]


def test_what_the_llm_reads(here, capsys, llm_server):
    ask(capsys, llm_setup(here, llm_server), "retriever")
    (path, _, body), = llm_server.requests
    system, user = body["messages"]
    assert path == "/v1/chat/completions" and body["model"] == "small-model"
    assert system == {"role": "system", "content": RULES}
    assert user["content"] == ('<source id="1" file="src/retriever.py">\n' + CODE.text + "\n</source>\n\n"
                               '<source id="2" file="my notes.txt">\n' + NOTES.text + "\n</source>\n\n"
                               "Question: retriever")


def test_question_is_cleaned(here, capsys, llm_server):
    ask(capsys, llm_setup(here, llm_server), "  retriever \t", "notes ")
    assert llm_server.requests[0][2]["messages"][1]["content"].endswith("\n\nQuestion: retriever notes")


def test_number_that_is_not_a_source(here, capsys, llm_server):
    llm_server.lines = answer_lines("Α [1]. Β [7][9].")
    out = ask(capsys, llm_setup(here, llm_server), "retriever").out
    assert sources(out)[0] == "[1] src/retriever.py"
    assert "[7]" in out.split("Sources:", 1)[1] and "[9]" in out.split("Sources:", 1)[1]


def test_answer_without_citations(here, capsys, llm_server):
    llm_server.lines = answer_lines("Δεν το βρήκα στα αρχεία σου.")
    out = ask(capsys, llm_setup(here, llm_server), "retriever").out
    assert sources(out) == ["[1] src/retriever.py  (not cited)", "[2] my notes.txt  (not cited)"]


def test_times_are_shown(here, capsys, llm_server):
    out = ask(capsys, llm_setup(here, llm_server), "retriever").out
    assert "ms" in out.split("Sources:", 1)[1]


def test_nothing_found_asks_no_llm(here, capsys, llm_server):
    out = ask(capsys, llm_setup(here, llm_server), "zzzzzz").out
    assert "No results" in out and "Sources:" not in out
    assert llm_server.requests == []


def test_question_goes_to_the_log(here, capsys, llm_server):
    ask(capsys, llm_setup(here, llm_server), "retriever")
    assert (here / "log" / "q.txt").read_text(encoding="utf-8") == "retriever\n"


# ---------- without an LLM (D121: the sources are shown anyway) ----------

def test_without_llm_only_the_sources(here, capsys):
    done = ask(capsys, llm_setup(here), "retriever")
    assert sources(done.out) == ["[1] src/retriever.py", "[2] my notes.txt"]
    assert "llm" in done.err and "error" not in done.err  # a note, not a problem


# ---------- the LLM has a problem: a message, and the sources are still shown ----------

def test_llm_program_is_closed(here, capsys):
    with socket.socket() as nobody:
        nobody.bind(("127.0.0.1", 0))

        class Closed:
            url = f"http://127.0.0.1:{nobody.getsockname()[1]}/v1"
        done = ask(capsys, llm_setup(here, Closed), "retriever")
    assert Closed.url in done.err and "Traceback" not in done.err
    assert sources(done.out) == ["[1] src/retriever.py", "[2] my notes.txt"]


def test_llm_does_not_have_the_model(here, capsys, llm_server):
    llm_server.status = 404
    llm_server.lines = [b'{"error": {"message": "model small-model not found"}}']
    done = ask(capsys, llm_setup(here, llm_server), "retriever")
    assert "model small-model not found" in done.err
    assert len(sources(done.out)) == 2


def test_answer_cut_in_the_middle(here, capsys, llm_server):
    llm_server.lines = answer_lines("Η απάντηση είναι")[:1] + [b"\n"]
    done = ask(capsys, llm_setup(here, llm_server), "retriever")
    assert done.out.startswith("Η απάντηση είναι")
    assert "before the end" in done.err
    assert len(sources(done.out)) == 2


# ---------- many questions, one after the other ----------

def test_without_a_question_it_keeps_asking(here, capsys, monkeypatch, llm_server):
    yaml_file = llm_setup(here, llm_server)
    monkeypatch.setattr("sys.stdin", io.StringIO("retriever\n\n  \nπτυχιακή\n"))
    out = ask(capsys, yaml_file).out
    assert out.count("Sources:") == 2
    questions = [r[2]["messages"][1]["content"].rsplit("Question: ", 1)[1] for r in llm_server.requests]
    assert questions == ["retriever", "πτυχιακή"]


# a closed LLM program does not stop the next questions
def test_error_in_one_question_does_not_stop_the_rest(here, capsys, monkeypatch, llm_server):
    yaml_file = llm_setup(here, llm_server)
    llm_server.status = 500
    llm_server.lines = [b"broken"]
    monkeypatch.setattr("sys.stdin", io.StringIO("retriever\nπτυχιακή\n"))
    done = ask(capsys, yaml_file)
    assert done.out.count("Sources:") == 2 and done.err.count("500") == 2


# ---------- what stops the command before any question ----------

def test_no_documents(here, capsys, llm_server):
    yaml_file = llm_setup(here, llm_server)
    (here / "out" / "docs" / "documents.jsonl").unlink()
    assert "ingest" in fails(capsys, "ask", yaml_file, "retriever")
    assert llm_server.requests == []


# the files were read again after the chunks were made, so the places of the chunks are wrong
def test_documents_changed_after_chunking(here, capsys, llm_server):
    changed = [document("νέο κείμενο " + c.text, c.file_path.as_posix()) for c in WORDS]
    yaml_file = llm_setup(here, llm_server, documents=changed)
    assert "chunk" in fails(capsys, "ask", yaml_file, "retriever")
    assert llm_server.requests == []


def test_empty_question(here, capsys, llm_server):
    assert "question" in fails(capsys, "ask", llm_setup(here, llm_server), "  ")


def test_wrong_llm_setting(here, capsys, llm_server):
    yaml_file = llm_setup(here, llm_server)
    yaml_file.write_text(yaml_file.read_text(encoding="utf-8").replace("model: small-model", "model: \"\""), encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        cli("ask", yaml_file, "retriever")


# ---------- search did not change ----------

def test_search_does_not_ask_the_llm(here, capsys, llm_server):
    out = run(capsys, "search", llm_setup(here, llm_server), "retriever").out
    assert "Sources:" not in out and llm_server.requests == []
