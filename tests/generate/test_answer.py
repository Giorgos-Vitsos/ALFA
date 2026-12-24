# the Assistant: a question in, an Answer out; what the terminal shows is made from it, so here nothing is printed
import pytest

from helpers.chunks import chunk, document
from helpers.llm_server import answer_lines
from rag_fs.config import Config, IndexConfig, LLMConfig, RetrievalConfig
from rag_fs.generate.answer import Assistant
from rag_fs.index.store import SearchIndex
from rag_fs.retrieve.retriever import Retriever

TEXTS = {"flat.txt": "The rent of the flat is 450 euro", "cat.txt": "The cat is called Moka"}
CHUNKS = {path: chunk(path, text, path) for path, text in TEXTS.items()}
NO_LLM = LLMConfig()


def assistant(llm=NO_LLM, log=""):
    config = Config(index=IndexConfig(query_log=str(log)), retrieval=RetrievalConfig(retriever="bm25", rerank=False), llm=llm)
    retriever = Retriever(config.retrieval, SearchIndex.build(list(CHUNKS.values())), None, None, None, {})
    return Assistant(retriever, "bm25", CHUNKS, [document(text, path) for path, text in TEXTS.items()], config)


@pytest.fixture
def llm(llm_server):
    return LLMConfig(provider="server", base_url=llm_server.url, model="small", timeout=5)


@pytest.fixture(autouse=True)
def prints_nothing(capfd):
    yield
    assert capfd.readouterr().out == ""


def test_without_an_llm_only_the_sources():
    answer = assistant().answer("rent")
    assert [(s.number, s.file_path.as_posix(), s.text) for s in answer.sources] == [(1, "flat.txt", TEXTS["flat.txt"])]
    assert (answer.question, answer.text, answer.seconds, answer.citations, answer.error) == ("rent", "", None, None, "")
    assert answer.search_ms > 0


def test_the_answer_comes_in_pieces_and_whole(llm, llm_server):
    llm_server.lines = answer_lines("450 ", "euro [1]")
    shown = []
    answer = assistant(llm).answer("rent", shown.append)
    assert shown == ["450 ", "euro [1]"] and answer.text == "450 euro [1]"
    assert answer.citations is not None and answer.seconds is not None and answer.error == ""


# the evaluation of the answers reads only the result
def test_nobody_has_to_look(llm, llm_server):
    llm_server.lines = answer_lines("450 euro [1]")
    assert assistant(llm).answer("rent").text == "450 euro [1]"


def test_nothing_found_does_not_ask_the_llm(llm, llm_server):
    answer = assistant(llm).answer("zzzz")
    assert answer.sources == [] and answer.text == "" and llm_server.requests == []


# an error of the llm keeps the sources, and what failed is not part of the conversation
def test_an_llm_that_fails(llm, llm_server):
    llm_server.status = 500
    helper = assistant(llm)
    answer = helper.answer("rent")
    assert answer.error and answer.citations is None and len(answer.sources) == 1
    llm_server.status, llm_server.lines = 200, answer_lines("Moka [1]")
    assert helper.answer("cat").error == ""
    roles = [m["role"] for m in llm_server.requests[-1][2]["messages"]]
    assert "assistant" not in roles


def test_the_log_has_what_the_user_wrote(tmp_path):
    assistant(log=tmp_path / "q.txt").answer("rent")
    assert (tmp_path / "q.txt").read_text(encoding="utf-8") == "rent\n"
