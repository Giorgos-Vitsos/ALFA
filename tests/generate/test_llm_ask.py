"""ask: sends the messages to the LLM and gives its answer, piece by piece.

The LLM runs in another program (Ollama, LM Studio, llama.cpp or an online service), and all of them speak the
same way: a POST to <base_url>/chat/completions. Here a small fake server takes its place, so the tests need no
model and no internet.
"""
import socket

import pytest

from helpers.cases import cases
from helpers.llm_server import ANSWER
from rag_fs.config import LLMConfig
from rag_fs.generate.llm import LLMError, ask

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Question: πόσο ήταν το ρεύμα;"}]


@pytest.fixture
def server(llm_server):
    return llm_server


def settings(server, **changes):
    return LLMConfig(**{"provider": "server", "base_url": server.url, "model": "small-model", **changes})


def error_of(config):
    with pytest.raises(LLMError) as error:
        list(ask(MESSAGES, config))
    return str(error.value)


# ---------- what is sent and what comes back ----------

def test_answer_comes_back(server):
    assert list(ask(MESSAGES, settings(server))) == ["71,2 ", "€ [1]"]


def test_what_is_sent(server):
    list(ask(MESSAGES, settings(server, max_tokens=50, temperature=0.5)))
    (path, headers, body), = server.requests
    assert path == "/v1/chat/completions"
    assert headers["Content-Type"] == "application/json"
    assert body == {"model": "small-model", "messages": MESSAGES, "stream": True, "max_tokens": 50, "temperature": 0.5}


def test_slash_at_the_end_of_the_address(server):
    list(ask(MESSAGES, settings(server, base_url=server.url + "/")))
    assert server.requests[0][0] == "/v1/chat/completions"


def test_first_piece_comes_before_the_answer_is_finished(server):
    server.wait_before_last.clear()
    server.lines = [ANSWER[0], ANSWER[1] + ANSWER[2]]
    answer = ask(MESSAGES, settings(server, timeout=5))
    assert next(answer) == "71,2 "  # the server has not sent the rest yet
    server.wait_before_last.set()
    assert list(answer) == ["€ [1]"]


# ---------- the key of an online service ----------

def test_local_server_needs_no_key(server):
    list(ask(MESSAGES, settings(server)))
    assert server.requests[0][1]["Authorization"] is None


def test_key_is_read_from_the_environment(server, monkeypatch):
    monkeypatch.setenv("MY_KEY", " secret-123\n")
    list(ask(MESSAGES, settings(server, api_key_env="MY_KEY")))
    assert server.requests[0][1]["Authorization"] == "Bearer secret-123"


@cases("value", {"missing": None, "empty": "", "only spaces": "  "})
def test_key_that_is_not_there(server, monkeypatch, value):
    monkeypatch.delenv("MY_KEY", raising=False)
    if value is not None:
        monkeypatch.setenv("MY_KEY", value)
    assert "MY_KEY" in error_of(settings(server, api_key_env="MY_KEY"))
    assert server.requests == []


# ---------- what can go wrong ----------

def test_no_llm_in_the_settings():
    assert "no llm" in error_of(LLMConfig())


def test_server_is_not_open():
    with socket.socket() as taken:  # a port where nobody listens
        taken.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{taken.getsockname()[1]}/v1"
        assert url in error_of(LLMConfig(provider="server", base_url=url, model="m"))


def test_server_says_why_it_refuses(server):
    server.status = 404
    server.lines = [b'{"error": {"message": "model small-model not found"}}']
    error = error_of(settings(server))
    assert "404" in error and "model small-model not found" in error


def test_server_stops_answering(server):
    server.wait_before_last.clear()
    server.lines = [ANSWER[0], ANSWER[1]]
    pieces = []
    with pytest.raises(LLMError) as error:
        for piece in ask(MESSAGES, settings(server, timeout=1)):
            pieces.append(piece)
    assert pieces == ["71,2 "]
    assert server.url in str(error.value)


def test_answer_that_was_cut(server):
    server.lines = [ANSWER[0], b"\n"]
    assert "before the end" in error_of(settings(server))
