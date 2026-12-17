"""The text that the LLM reads around a chunk.

widen(text, start, end, margin, whole) -> (start, end)
    A file of up to `whole` characters is given complete. In a bigger file the span grows by `margin`
    characters on each side, and then goes on to the edge of that line, so a row of a table or a line of
    code is not cut. A line that needs more than another `margin` is cut between two words instead.

join_spans(spans) -> spans
    Spans of the same file, best first. The ones that overlap or touch become one, so the LLM does not
    read the same text twice. The joined span takes the place of its best part.
"""
import random

from helpers.cases import cases
from rag_fs.generate.context import join_spans, widen

LINES = "line one\nline two\nline three\nline four\nline five\nline six\n"


def span_of(text, part):
    start = text.index(part)
    return start, start + len(part)


def widened(text, part, margin, whole=0):
    start, end = widen(text, *span_of(text, part), margin, whole)
    return text[start:end]


# ---------- widen: a small file is given whole ----------

@cases("whole, expected", {
    "smaller than the limit": (len(LINES) + 1, LINES),
    "exactly at the limit": (len(LINES), LINES),
    "one character over the limit": (len(LINES) - 1, "line three"),
})
def test_small_file_is_given_whole(whole, expected):
    assert widened(LINES, "line three", margin=0, whole=whole) == expected


def test_empty_file():
    assert widen("", 0, 0, 100, 100) == (0, 0)
    assert widen("", 0, 0, 100, 0) == (0, 0)


# ---------- widen: whole lines ----------

@cases("margin, expected", {
    "no margin changes nothing": (0, "line three"),
    "inside the next lines": (5, "line two\nline three\nline four"),
    "exactly to the edge of the next lines": (9, "line two\nline three\nline four"),
    "more than the file has": (500, LINES),
})
def test_grows_to_whole_lines(margin, expected):
    assert widened(LINES, "line three", margin).strip("\n") == expected.strip("\n")


def test_edge_of_the_line_can_be_one_more_margin_away():
    text = "aaaa bbbb\nCHUNK\ncccc dddd"
    # both lines end 10 characters away from the chunk
    assert widened(text, "CHUNK", margin=5) == text
    assert widened("z\n" + text + "\nz", "CHUNK", margin=5) == text
    assert widened("z\n" + text + "\nz", "CHUNK", margin=4).split() == ["CHUNK"]


def test_chunk_in_the_middle_of_a_line_gets_the_whole_line():
    text = "skip this line please\nMonth: March | Type: power | Amount: 64\nskip this line too please"
    assert widened(text, "Type: power", margin=14) == "Month: March | Type: power | Amount: 64"


def test_first_chunk_grows_only_forward():
    start, end = widen(LINES, *span_of(LINES, "line one"), 5, 0)
    assert start == 0
    assert LINES[start:end].strip() == "line one\nline two"


def test_last_chunk_grows_only_backward():
    text = LINES.strip()
    start, end = widen(text, *span_of(text, "line six"), 5, 0)
    assert end == len(text)
    assert text[start:end] == "line five\nline six"


def test_greek_text_is_counted_in_characters():
    text = "Άρθρο ένα\nΆρθρο δύο\nΆρθρο τρία\nΆρθρο πέντε"
    assert widened(text, "Άρθρο δύο", margin=6) == "Άρθρο ένα\nΆρθρο δύο\nΆρθρο τρία"


# ---------- widen: lines that are too long ----------

LONG_LINE = "one two three alpha beta gamma delta CHUNK epsilon zeta eta theta iota kappa lambda"


def test_long_line_is_cut_between_words():
    # 7 characters forward fall inside "epsilon", and the edges of the line are too far
    assert widened(LONG_LINE, "CHUNK", margin=7).split() == ["delta", "CHUNK"]


def test_long_line_keeps_the_words_that_fit():
    assert widened(LONG_LINE, "CHUNK", margin=12).split() == ["gamma", "delta", "CHUNK", "epsilon"]


def test_one_side_can_be_a_line_and_the_other_a_cut():
    text = "short\nCHUNK " + "word " * 50
    assert widened(text, "CHUNK", margin=10).split() == ["short", "CHUNK", "word", "word"]


def test_text_without_spaces_is_not_cut_in_the_middle():
    text = "x" * 100 + " CHUNK " + "y" * 100
    assert widened(text, "CHUNK", margin=10).strip() == "CHUNK"


# ---------- widen: rules that hold for every text ----------

def random_text(rng):
    return "".join(rng.choice("abγδ  \n") for _ in range(rng.randrange(1, 120)))


def test_rules_on_random_texts():
    rng = random.Random(14)
    for _ in range(3000):
        text = random_text(rng)
        start = rng.randrange(len(text) + 1)
        end = rng.randrange(start, len(text) + 1)
        margin = rng.randrange(25)
        new_start, new_end = widen(text, start, end, margin, 0)
        assert 0 <= new_start <= start and end <= new_end <= len(text)  # never loses text of the chunk
        assert start - new_start <= 2 * margin and new_end - end <= 2 * margin  # never grows without a limit
        if new_start < start:  # a new edge is never inside a word
            assert new_start == 0 or text[new_start - 1].isspace()
        if new_end > end:
            assert new_end == len(text) or text[new_end].isspace()


# ---------- join_spans ----------

@cases("spans, expected", {
    "nothing": ([], []),
    "one": ([(3, 9)], [(3, 9)]),
    "far from each other": ([(50, 60), (0, 10)], [(50, 60), (0, 10)]),
    "they overlap": ([(0, 10), (8, 20)], [(0, 20)]),
    "the second is before the first": ([(8, 20), (0, 10)], [(0, 20)]),
    "they touch": ([(0, 10), (10, 20)], [(0, 20)]),
    "one character between them": ([(0, 10), (11, 20)], [(0, 10), (11, 20)]),
    "the same twice": ([(5, 9), (5, 9)], [(5, 9)]),
    "a small one inside a big one": ([(0, 100), (40, 50)], [(0, 100)]),
    "a big one around a small one": ([(40, 50), (0, 100)], [(0, 100)]),
    "the last one connects the others": ([(0, 10), (20, 30), (8, 22)], [(0, 30)]),
    "the joined span takes the best place": (
        [(100, 110), (0, 10), (50, 60), (105, 120)], [(100, 120), (0, 10), (50, 60)]),
    "a connection in the middle of others": (
        [(200, 210), (0, 10), (300, 310), (20, 30), (9, 21)], [(200, 210), (0, 30), (300, 310)]),
})
def test_join_spans(spans, expected):
    assert join_spans(spans) == expected


def test_join_spans_does_not_change_its_input():
    spans = [(0, 10), (5, 20), (30, 40)]
    join_spans(spans)
    assert spans == [(0, 10), (5, 20), (30, 40)]


def test_join_spans_on_random_spans():
    rng = random.Random(14)
    for _ in range(3000):
        spans = []
        for _ in range(rng.randrange(7)):
            start = rng.randrange(40)
            spans.append((start, start + rng.randrange(1, 12)))
        joined = join_spans(spans)
        before = {place for start, end in spans for place in range(start, end)}
        after = [place for start, end in joined for place in range(start, end)]
        assert sorted(after) == sorted(before)  # the same text, every character once
        ordered = sorted(joined)
        assert all(a[1] < b[0] for a, b in zip(ordered, ordered[1:]))  # nothing left to join
        best = [min(i for i, (s, e) in enumerate(spans) if start <= s and e <= end) for start, end in joined]
        assert best == sorted(best)  # best first
