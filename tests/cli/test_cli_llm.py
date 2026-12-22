# alfa ask (D121, D163): the answer of the LLM from the best parts of the files, and under it the sources
import io
import json
import socket
from dataclasses import replace
from datetime import datetime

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


def test_llm_reads_when_each_file_was_changed(here, capsys, llm_server):
    days = {CODE.file_path: datetime(2024, 10, 31, 0, 10), NOTES.file_path: datetime(2021, 2, 13, 12, 0)}
    documents = [replace(d, last_modified=days[d.file_path].timestamp()) if d.file_path in days else d for d in DOCUMENTS]
    ask(capsys, llm_setup(here, llm_server, documents), "retriever")
    content = llm_server.requests[0][2]["messages"][1]["content"]
    assert '<source id="1" file="src/retriever.py" modified="2024-10-31">\n' in content
    assert '<source id="2" file="my notes.txt" modified="2021-02-13">\n' in content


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


# ---------- a conversation: the last questions are remembered (D167) ----------

def conversation(capsys, monkeypatch, yaml_file, *lines):
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(line + "\n" for line in lines)))
    return ask(capsys, yaml_file)


def asked(server):
    return [r[2]["messages"][1]["content"] for r in server.requests]


def test_follow_up_is_found_with_the_question_before(here, capsys, monkeypatch, llm_server):
    # "zzzzzz" alone finds nothing, after "retriever" the search has both
    yaml_file = llm_setup(here, llm_server)
    assert "No results" in ask(capsys, yaml_file, "zzzzzz").out
    out = conversation(capsys, monkeypatch, yaml_file, "retriever", "zzzzzz").out
    assert out.count("Sources:") == 2 and "No results" not in out


def test_llm_reads_the_conversation_before(here, capsys, monkeypatch, llm_server):
    llm_server.lines = answer_lines("Ο retriever ", "βρίσκει chunks [1][2].")
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), "retriever", "zzzzzz")
    first, second = asked(llm_server)
    assert not first.startswith("Earlier")
    assert second.startswith("Earlier in this conversation:\nQuestion: retriever\nAnswer: Ο retriever βρίσκει chunks.\n\n<source")
    assert second.endswith("\n\nQuestion: zzzzzz")


def test_only_the_last_two_are_remembered(here, capsys, monkeypatch, llm_server):
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), "retriever", "πτυχιακή", "notes", "retriever")
    last = asked(llm_server)[-1].split("\n\n<source", 1)[0]
    assert last == ("Earlier in this conversation:\nQuestion: πτυχιακή\nAnswer: 71,2 €\n"
                    "Question: notes\nAnswer: 71,2 €")


def test_clear_forgets_the_conversation(here, capsys, monkeypatch, llm_server):
    yaml_file = llm_setup(here, llm_server)
    done = conversation(capsys, monkeypatch, yaml_file, "retriever", "/clear", "zzzzzz")
    assert done.out.count("Sources:") == 1 and "No results" in done.out
    assert len(llm_server.requests) == 1  # /clear is not a question
    assert (here / "log" / "q.txt").read_text(encoding="utf-8") == "retriever\nzzzzzz\n"


def test_after_clear_it_remembers_again(here, capsys, monkeypatch, llm_server):
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), "retriever", "/clear", "πτυχιακή", "notes")
    first, second, third = asked(llm_server)
    assert not second.startswith("Earlier")
    assert third.startswith("Earlier in this conversation:\nQuestion: πτυχιακή\n") and "retriever" not in third.split("<source")[0]


def test_log_has_the_questions_as_they_were_written(here, capsys, monkeypatch, llm_server):
    # the log is for the evaluation (D148), so it keeps what the user wrote, not what was searched
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), "retriever", "zzzzzz")
    assert (here / "log" / "q.txt").read_text(encoding="utf-8") == "retriever\nzzzzzz\n"


def test_memory_can_be_turned_off(here, capsys, monkeypatch, llm_server):
    yaml_file = llm_setup(here, llm_server)
    yaml_file.write_text(yaml_file.read_text(encoding="utf-8") + "context:\n  history: 0\n", encoding="utf-8")
    out = conversation(capsys, monkeypatch, yaml_file, "retriever", "zzzzzz").out
    assert "No results" in out and len(llm_server.requests) == 1


def test_memory_works_without_an_llm(here, capsys, monkeypatch):
    # only the sources are shown, but the follow-up is still found
    out = conversation(capsys, monkeypatch, llm_setup(here), "retriever", "zzzzzz").out
    assert out.count("Sources:") == 2


def test_failed_answer_is_remembered_without_text(here, capsys, monkeypatch, llm_server):
    llm_server.status = 500
    llm_server.lines = [b"broken"]
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), "retriever", "zzzzzz")
    assert asked(llm_server)[1].startswith("Earlier in this conversation:\nQuestion: retriever\nAnswer: (no answer)\n\n")


def test_one_question_has_no_conversation(here, capsys, llm_server):
    ask(capsys, llm_setup(here, llm_server), "retriever")
    assert not asked(llm_server)[0].startswith("Earlier")


def test_answer_cut_in_the_middle_is_not_remembered(here, capsys, monkeypatch, llm_server):
    # half an answer can say the opposite of the whole one
    llm_server.lines = answer_lines("Η απάντηση είναι")[:1] + [b"\n"]
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), "retriever", "πτυχιακή")
    assert asked(llm_server)[1].startswith("Earlier in this conversation:\nQuestion: retriever\nAnswer: (no answer)\n\n")


def test_question_that_found_nothing_is_remembered(here, capsys, monkeypatch, llm_server):
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), "zzzzzz", "retriever")
    assert asked(llm_server)[0].startswith("Earlier in this conversation:\nQuestion: zzzzzz\nAnswer: (no answer)\n\n")


# ---------- greeklish: the LLM reads the question in Greek (D168) ----------

GREEKLISH = "ekleisa karavi alla den thimame to retriever"


def test_greeklish_question_goes_to_the_llm_in_greek(here, capsys, llm_server):
    ask(capsys, llm_setup(here, llm_server), GREEKLISH)
    question = asked(llm_server)[0].rsplit("\n\nQuestion: ", 1)[1]
    assert question.startswith("έκλεισα καράβι αλλά δεν θυμάμαι το ")


def test_greek_question_is_shown_under_the_answer(here, capsys, llm_server):
    out = ask(capsys, llm_setup(here, llm_server), GREEKLISH).out
    shown = [line for line in out.splitlines() if line.startswith("greek: ")]
    assert shown == ["greek: " + asked(llm_server)[0].rsplit("\n\nQuestion: ", 1)[1]]


def test_english_question_is_not_changed_or_shown(here, capsys, llm_server):
    out = ask(capsys, llm_setup(here, llm_server), "which file has the retriever").out
    assert asked(llm_server)[0].endswith("\n\nQuestion: which file has the retriever")
    assert "greek: " not in out


def test_log_has_the_greeklish_as_it_was_written(here, capsys, llm_server):
    ask(capsys, llm_setup(here, llm_server), GREEKLISH)
    assert (here / "log" / "q.txt").read_text(encoding="utf-8") == GREEKLISH + "\n"


def test_conversation_remembers_the_greek_question(here, capsys, monkeypatch, llm_server):
    conversation(capsys, monkeypatch, llm_setup(here, llm_server), GREEKLISH, "retriever")
    assert asked(llm_server)[1].startswith("Earlier in this conversation:\nQuestion: έκλεισα καράβι")


def test_greeklish_without_an_llm_shows_nothing_more(here, capsys):
    out = ask(capsys, llm_setup(here), GREEKLISH).out
    assert "greek: " not in out and "Sources:" in out
