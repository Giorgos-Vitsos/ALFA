"""Which chunks are a right answer to a question. Every number of the evaluation is counted from this.

is_relevant(chunk, gold) -> bool
    gold is the list of the answers (GoldSpan) of one question
    the chunk and one of the answers share at least half of the smaller of the two
relevant_chunks(chunks, gold) -> set of chunk_id
"""
from pathlib import Path

import pytest

from helpers.cases import cases
from helpers.chunks import chunks_of
from rag_fs.eval.relevance import is_relevant, relevant_chunks
from rag_fs.models import Chunk, Document, GoldSpan

A, B = Path("home/a.txt"), Path("old/a copy.txt")


def chunk(start, end, path=A):
    return Chunk(f"{path.as_posix()}#{start}-{end}", path, start, end, "x" * (end - start), "", "prose", "content_aware")


def doc(path, text, sha="sha a"):
    return Document(path, "root_0", path.suffix, text, 0.0, "prose", "ok", sha)


def gold(*places, path=A):
    return [GoldSpan(path, start, end, "x" * (end - start), "sha") for start, end in places]


# ---------- is_relevant ----------

# the answer is the characters 100 to 200
@cases("start, end, expected", {
    "the same place": (100, 200, True),
    "answer inside a big chunk": (0, 2000, True),
    "small chunk inside the answer": (140, 150, True),
    "exactly half, from the left": (0, 150, True),
    "exactly half, from the right": (150, 400, True),
    "a bit less than half, from the left": (0, 149, False),
    "a bit less than half, from the right": (151, 400, False),
    "small chunk, exactly half of it": (190, 210, True),
    "small chunk, less than half of it": (191, 211, False),
    "ends where the answer starts": (0, 100, False),
    "starts where the answer ends": (200, 300, False),
    "far before": (0, 20, False),
    "far after": (900, 950, False),
})
def test_half_of_the_smaller(start, end, expected):
    assert is_relevant(chunk(start, end), gold((100, 200))) is expected


# 5 of 9 characters is more than half, 4 of 9 is not
@cases("end, expected", {"5 of 9": (105, True), "4 of 9": (104, False)})
def test_half_of_an_odd_length(end, expected):
    assert is_relevant(chunk(0, end), gold((100, 109))) is expected


def test_same_place_in_another_file():
    assert is_relevant(chunk(100, 200, B), gold((100, 200))) is False
    assert is_relevant(chunk(100, 200, B), gold((0, 10)) + gold((100, 200), path=B)) is True


def test_any_of_the_answers_is_enough():
    answers = gold((0, 10), (100, 200), (900, 950))
    assert is_relevant(chunk(90, 220), answers) is True
    assert is_relevant(chunk(890, 960), answers) is True
    assert is_relevant(chunk(300, 400), answers) is False


def test_two_small_parts_are_not_added():
    # 40 of 100 from the one answer and 40 of 100 from the other: neither can be read
    assert is_relevant(chunk(160, 340), gold((100, 200), (300, 400))) is False


def test_no_answers():
    assert is_relevant(chunk(0, 100), []) is False


# a photo without text is found by its name: the answer is the file itself (0, 0)
def test_whole_file():
    assert is_relevant(chunk(0, 0), gold((0, 0))) is True
    assert is_relevant(chunk(0, 0, B), gold((0, 0))) is False


# ---------- relevant_chunks ----------

def test_relevant_chunks():
    chunks = [chunk(0, 120), chunk(100, 220), chunk(200, 300), chunk(100, 220, B)]
    assert relevant_chunks(chunks, gold((110, 210))) == {"home/a.txt#100-220"}
    assert relevant_chunks(chunks, gold((110, 210)) + gold((110, 210), path=B)) == {"home/a.txt#100-220", "old/a copy.txt#100-220"}
    assert relevant_chunks(chunks, []) == set()


def test_answer_in_two_chunks_that_overlap():
    assert relevant_chunks([chunk(0, 200), chunk(150, 350), chunk(340, 500)], gold((155, 195))) == {"home/a.txt#0-200", "home/a.txt#150-350"}


# the real chunker: an answer of a few words, a line or many lines always has a chunk
@pytest.mark.parametrize("words, overlap", [(12, 0.2), (40, 0.0), (400, 0.2)])
def test_every_answer_has_a_chunk(words, overlap):
    lines = [f"Line {i} says that the room {i * 7} costs {i * 13} euro a month." for i in range(40)]
    text = "\n".join(lines)
    document = doc(A, text)
    chunks = chunks_of(document, words=words, overlap=overlap)
    for i, line in enumerate(lines):
        start = text.index(line)
        answers = [(start + line.index("room"), start + line.index(" euro")), (start, start + len(line))]
        answers += [(start, start + len("\n".join(lines[i:i + count]))) for count in (3, 10)]
        for a, b in answers:
            assert relevant_chunks(chunks, gold((a, b))), text[a:b]
