"""read_pieces: the answer of the LLM, piece by piece, from the lines that the server sends.

The server does not wait for the whole answer. It sends a line for every few letters:

    data: {"choices": [{"delta": {"content": "Το ρεύμα"}, "finish_reason": null}]}

    data: {"choices": [{"delta": {"content": " ήταν 71,2 € [1]"}, "finish_reason": null}]}

    data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    data: [DONE]

read_pieces(lines) gives "Το ρεύμα" and then " ήταν 71,2 € [1]". Whatever goes wrong is an LLMError, and the
pieces that came before it are not lost.
"""
import json

import pytest

from helpers.cases import cases
from rag_fs.generate.llm import LLMError, read_pieces

DONE = b"data: [DONE]\n"


# one line as the server sends it
def event(content=None, finish=None):
    delta = {} if content is None else {"content": content}
    data = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(data, ensure_ascii=False)}\n".encode()


# the pieces that came before the error, and the error
def pieces_and_error(lines):
    pieces = []
    with pytest.raises(LLMError) as error:
        for piece in read_pieces(lines):
            pieces.append(piece)
    return pieces, str(error.value)


# ---------- a normal answer ----------

def test_pieces_come_in_order():
    lines = [event("Το ρεύμα"), b"\n", event(" ήταν 71,2 € [1]"), b"\n", event(finish="stop"), b"\n", DONE]
    assert list(read_pieces(lines)) == ["Το ρεύμα", " ήταν 71,2 € [1]"]


def test_every_piece_is_given_as_soon_as_it_comes():
    read = []

    def lines():
        for line in [event("one"), event("two"), event(finish="stop")]:
            read.append(line)
            yield line

    answer = read_pieces(lines())
    assert next(answer) == "one"
    assert len(read) == 1  # the second line was not needed yet


def test_spaces_and_new_lines_of_the_answer_are_kept():
    assert list(read_pieces([event(" a"), event("\n\n"), event(" "), event("b "), DONE])) == [" a", "\n\n", " ", "b "]


@cases("ending", {
    "stop and DONE": [event(finish="stop"), DONE],
    "only DONE": [DONE],
    "only stop": [event(finish="stop")],
    "the last piece says stop": [event("!", finish="stop")],
})
def test_ways_to_finish(ending):
    assert "".join(read_pieces([event("hello"), *ending])).startswith("hello")


def test_nothing_is_read_after_done():
    assert list(read_pieces([event("hello"), DONE, event("more")])) == ["hello"]


@cases("extra", {
    "empty line": b"\n",
    "windows line": b"\r\n",
    "sign that the server is alive": b": keep-alive\n",
    "name of the event": b"event: message\n",
    "first event has only the role": b'data: {"choices": [{"delta": {"role": "assistant", "content": ""}}]}\n',
    "content is null": b'data: {"choices": [{"delta": {"content": null}}]}\n',
    "the model is thinking": b'data: {"choices": [{"delta": {"reasoning_content": "hmm"}}]}\n',
    "numbers of tokens, without choices": b'data: {"choices": [], "usage": {"total_tokens": 9}}\n',
    "no choices at all": b'data: {"usage": {"total_tokens": 9}}\n',
    "no delta": b'data: {"choices": [{"index": 0}]}\n',
    "error is null": b'data: {"error": null, "choices": [{"delta": {"content": ""}}]}\n',
})
def test_lines_without_text_are_skipped(extra):
    assert list(read_pieces([extra, event("a"), extra, event("b"), extra, DONE])) == ["a", "b"]


def test_space_after_data_is_optional():
    assert list(read_pieces([event("a").replace(b"data: ", b"data:"), b"data:[DONE]\n"])) == ["a"]


# ---------- what can go wrong ----------

def test_server_stops_in_the_middle():
    pieces, error = pieces_and_error([event("half an"), event(" answer")])
    assert pieces == ["half an", " answer"]
    assert "before the end" in error


def test_answer_longer_than_the_limit():
    pieces, error = pieces_and_error([event("a long"), event(finish="length"), DONE])
    assert pieces == ["a long"]
    assert "max_tokens" in error


def test_limit_is_not_forgotten_when_more_lines_come():
    pieces, error = pieces_and_error([event("a long"), event(finish="length"), event(""), DONE])
    assert pieces == ["a long"]
    assert "max_tokens" in error


@cases("lines", {
    "only DONE": [DONE],
    "only stop": [event(finish="stop"), DONE],
    "only empty pieces": [event(""), event(finish="stop"), DONE],
})
def test_empty_answer(lines):
    pieces, error = pieces_and_error(lines)
    assert pieces == []
    assert "empty" in error


# a model that thinks can spend all its tokens before it writes anything
def test_limit_before_the_first_word():
    pieces, error = pieces_and_error([event(finish="length"), DONE])
    assert pieces == [] and "max_tokens" in error


@cases("data, message", {
    "with a message": ('{"error": {"message": "out of memory", "code": 500}}', "out of memory"),
    "only text": ('{"error": "model not loaded"}', "model not loaded"),
})
def test_error_in_the_middle_of_the_answer(data, message):
    pieces, error = pieces_and_error([event("The"), f"data: {data}\n".encode()])
    assert pieces == ["The"]
    assert error.endswith(f": {message}")  # only the message, not the whole dict


@cases("line", {
    "broken json": b'data: {"choices": [{"del\n',
    "not an object": b"data: 42\n",
})
def test_line_that_makes_no_sense(line):
    pieces, error = pieces_and_error([event("The"), line, DONE])
    assert pieces == ["The"]
    assert "cant read" in error
