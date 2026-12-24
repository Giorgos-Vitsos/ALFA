# cutting a text into pieces: windows of words, whole rows of a table, blocks between empty lines
import pytest

from helpers.cases import cases
from helpers.chunks import FUNCTIONS, LONG, MIXED, numbered, TABLE
from rag_fs.ingest.splitters import split_blocks, split_rows, split_windows


# ---------- windows of words ----------

def windows(text, words, overlap, start=0, end=None):
    if end is None:
        end = len(text)
    return [text[s:e] for s, e in split_windows(text, start, end, words, overlap)]


# (text, words, overlap, [text of each window])
WINDOW_CASES = {
    "empty text has no windows": ("", 5, 0.2, []),
    "only spaces has no windows": (" \n\t ", 5, 0.2, []),
    "fewer words than the size is one window": ("  α β γ\n", 5, 0.2, ["α β γ"]),
    "exactly the size is one window": ("α β γ δ ε", 5, 0.2, ["α β γ δ ε"]),
    "one word more makes a small last window": ("α β γ δ ε ζ", 5, 0.2, ["α β γ δ ε", "ε ζ"]),
    "no overlap": (numbered(10), 5, 0, ["w0 w1 w2 w3 w4", "w5 w6 w7 w8 w9"]),
    "half overlap": (numbered(8), 4, 0.5, ["w0 w1 w2 w3", "w2 w3 w4 w5", "w4 w5 w6 w7"]),
    "the last window has what is left": (numbered(9), 4, 0.5, ["w0 w1 w2 w3", "w2 w3 w4 w5", "w4 w5 w6 w7", "w6 w7 w8"]),
    "overlap below half a word is none": ("α β γ", 2, 0.2, ["α β", "γ"]),
    "window of one word": ("α β γ", 1, 0, ["α", "β", "γ"]),
    "spaces and new lines inside a window are kept": ("α  β\n\nγ\tδ", 2, 0, ["α  β", "γ\tδ"]),
    "punctuation belongs to its word": ("Γεια, σου! Τι κάνεις;", 2, 0, ["Γεια, σου!", "Τι κάνεις;"]),
    "no-break space separates words": ("α\xa0β γ", 2, 0, ["α\xa0β", "γ"]),
    "form feed separates words": ("α\x0cβ γ", 2, 0, ["α\x0cβ", "γ"]),
}


@cases("text, words, overlap, expected", WINDOW_CASES)
def test_split_windows(text, words, overlap, expected):
    assert windows(text, words, overlap) == expected


# offsets are positions in the whole text, not in the section
def test_split_windows_inside_a_range():
    text = "πριν α β γ δ μετά"
    start, end = text.index("α"), text.index(" μετά")
    assert windows(text, 3, 0, start, end) == ["α β γ", "δ"]


# 0.29 * 100 is 28.999... in floats: cutting the decimals would give 28
def test_split_windows_overlap_is_rounded():
    first, second = windows(numbered(200), 100, 0.29)[:2]
    assert len(set(first.split()) & set(second.split())) == 29


# settings that would give no window, gaps between windows, or a loop that never ends
@pytest.mark.parametrize("words, overlap", [(0, 0.2), (-5, 0.2), (5, -0.2), (5, 1), (5, 1.5), (5, 0.95)],
                         ids=["size 0", "negative size", "negative overlap", "overlap 1", "overlap above 1",
                              "overlap that rounds to the whole window"])
def test_split_windows_rejects_bad_settings(words, overlap):
    with pytest.raises(ValueError):
        windows("α β γ", words, overlap)


# for every text and setting: the windows are in order, start and end on a word, have the size
# (only the last may be smaller), share the overlap with the next one, and together hold every word
@pytest.mark.parametrize("text", [LONG, MIXED, numbered(401)], ids=["long", "mixed", "401 words"])
@pytest.mark.parametrize("words, overlap", [(400, 0.2), (5, 0.2), (3, 0.5), (1, 0), (7, 0)])
def test_split_windows_covers_the_words(text, words, overlap):
    found = split_windows(text, 0, len(text), words, overlap)
    shared = round(words * overlap)
    for i, (start, end) in enumerate(found):
        piece = text[start:end]
        assert piece == piece.strip() and piece
        assert start == 0 or text[start - 1].isspace()
        assert end == len(text) or text[end].isspace()
        count = len(piece.split())
        if i < len(found) - 1:
            assert count == words
        else:
            assert count <= words
        if i > 0:
            last_start, last_end = found[i - 1]
            assert last_start < start and last_end < end
            if start < last_end:
                assert len(text[start:last_end].split()) == shared
            else:
                assert shared == 0
                assert text[last_end:start].split() == []  # no word is left between two windows
    assert found[0][0] == len(text) - len(text.lstrip())  # starts at the first word
    assert found[-1][1] == len(text.rstrip())  # ends at the last word


# ---------- groups of whole rows, at most `rows` rows and at most `words` words (D111) ----------

def row_groups(text, rows, words, start=0, end=None):
    if end is None:
        end = len(text)
    return [text[s:e] for s, e in split_rows(text, start, end, rows, words)]


# (text, rows, words, [text of each group])
ROW_CASES = {
    "empty text has no groups": ("", 20, 400, []),
    "only spaces and new lines has no groups": (" \n\n\t\n", 20, 400, []),
    "fewer rows than the limit is one group": ("a: 1\nb: 2", 20, 400, ["a: 1\nb: 2"]),
    "exactly the limit is one group": ("a\nb", 2, 400, ["a\nb"]),
    "one row more starts a new group": ("a\nb\nc", 2, 400, ["a\nb", "c"]),
    "groups do not overlap": ("a\nb\nc\nd\ne", 2, 400, ["a\nb", "c\nd", "e"]),
    "the word limit closes a group": ("α β\nγ δ\nε ζ", 20, 4, ["α β\nγ δ", "ε ζ"]),
    "a row longer than the word limit is a group of its own and is not cut": (
        "α\nβ γ δ ε\nζ", 20, 3, ["α", "β γ δ ε", "ζ"]),
    "a first row longer than the word limit": ("α β γ δ\nε", 20, 3, ["α β γ δ", "ε"]),
    "empty lines are not rows": ("a\n\n\nb\n  \nc", 2, 400, ["a\n\n\nb", "c"]),
    "spaces around the group are left out": ("  a: 1  \n b: 2 \n", 20, 400, ["a: 1  \n b: 2"]),
    "the sheet heading counts as a row": ("# Sheet: Α\nx: 1\ny: 2", 2, 400, ["# Sheet: Α\nx: 1", "y: 2"]),
    "only \\n breaks a row": ("a\x0cb\nc", 1, 400, ["a\x0cb", "c"]),
    "a row of one word": ("a\nb", 1, 1, ["a", "b"]),
}


@cases("text, rows, words, expected", ROW_CASES)
def test_split_rows(text, rows, words, expected):
    assert row_groups(text, rows, words) == expected


# offsets are positions in the whole text, not in the section
def test_split_rows_inside_a_range():
    text = "πριν\nα: 1\nβ: 2\nμετά"
    start, end = text.index("α"), text.index("\nμετά")
    assert row_groups(text, 1, 400, start, end) == ["α: 1", "β: 2"]


@pytest.mark.parametrize("rows, words", [(0, 400), (-1, 400), (20, 0), (20, -5)],
                         ids=["no rows", "negative rows", "no words", "negative words"])
def test_split_rows_rejects_bad_settings(rows, words):
    with pytest.raises(ValueError):
        row_groups("a\nb", rows, words)


# for every setting: the groups are in order, do not overlap, keep whole rows, keep the limits
# (a single long row may pass the word limit), hold every row once, and a group closes only
# when the next row would break a limit
@pytest.mark.parametrize("rows, words", [(20, 400), (20, 30), (5, 1000), (1, 400), (50, 8), (10, 3)])
def test_split_rows_keeps_whole_rows(rows, words):
    found = split_rows(TABLE, 0, len(TABLE), rows, words)
    groups = [[line.strip() for line in TABLE[s:e].split("\n") if line.strip()] for s, e in found]
    assert [line for group in groups for line in group] == [line.strip() for line in TABLE.split("\n") if line.strip()]
    for i, (start, end) in enumerate(found):
        piece = TABLE[start:end]
        assert piece == piece.strip() and piece
        assert start == 0 or TABLE[start - 1] == "\n"
        assert end == len(TABLE) or TABLE[end] == "\n"
        size = sum(len(line.split()) for line in groups[i])
        assert len(groups[i]) <= rows
        assert size <= words or len(groups[i]) == 1
        if i > 0:
            assert found[i - 1][1] < start
            last = groups[i - 1]
            assert len(last) == rows or sum(len(line.split()) for line in last) + len(groups[i][0].split()) > words


# ---------- blocks between empty lines, cut before the least indented one (D112) ----------

def blocks(text, words, start=0, end=None):
    if end is None:
        end = len(text)
    return [text[s:e] for s, e in split_blocks(text, start, end, words)]


TWO_FUNCTIONS = "def f():\n    a = 1\n\n    b = 2\n\ndef g():\n    c = 3\n\n    d = 4"
# (text, words, [text of each chunk])
BLOCK_CASES = {
    "empty text has no chunks": ("", 400, []),
    "only spaces and new lines has no chunks": ("  \n\n\t\n", 400, []),
    "small code is one chunk": ("x = 1\ny = 2", 400, ["x = 1\ny = 2"]),
    "exactly the limit stays one chunk": ("x = 1\n\ny = 2", 6, ["x = 1\n\ny = 2"]),
    "empty lines inside a function keep it in one chunk": (
        "def f():\n    a = 1\n\n    b = 2", 400, ["def f():\n    a = 1\n\n    b = 2"]),
    "a full chunk is cut before the next function": (
        TWO_FUNCTIONS, 10, ["def f():\n    a = 1\n\n    b = 2", "def g():\n    c = 3\n\n    d = 4"]),
    "a function is not cut at its empty line": (
        TWO_FUNCTIONS, 14, ["def f():\n    a = 1\n\n    b = 2", "def g():\n    c = 3\n\n    d = 4"]),
    "on a tie the latest place is cut": (
        "def a(): x\n\ndef b(): y\n\ndef c(): z", 7, ["def a(): x\n\ndef b(): y", "def c(): z"]),
    "the rest after a cut can need one more cut": (
        "a\n\nb\n\n    c d e f\n\n    g h i", 6, ["a", "b\n\n    c d e f", "g h i"]),
    "a block bigger than the limit is cut into whole lines": ("a b c\nd e f\ng h", 4, ["a b c", "d e f", "g h"]),
    "a big block closes the chunk before it": ("x\n\na b c\nd e f\n\ny", 4, ["x", "a b c", "d e f", "y"]),
    "lines with only spaces are empty lines": ("x = 1\n   \ny = 2", 3, ["x = 1", "y = 2"]),
    "a hash is not a heading in code": ("# load\nx = 1\n\n# save\ny = 2", 400, ["# load\nx = 1\n\n# save\ny = 2"]),
}


@cases("text, words, expected", BLOCK_CASES)
def test_split_blocks(text, words, expected):
    assert blocks(text, words) == expected


# offsets are positions in the whole text
def test_split_blocks_inside_a_range():
    text = "πριν\n\nx = 1\n\ny = 2\n\nμετά"
    start, end = text.index("x"), text.index("\n\nμετά")
    assert blocks(text, 3, start, end) == ["x = 1", "y = 2"]


@pytest.mark.parametrize("text", ["x = 1", ""], ids=["code", "empty"])
@pytest.mark.parametrize("words", [0, -1])
def test_split_blocks_rejects_bad_settings(text, words):
    with pytest.raises(ValueError):
        blocks(text, words)


# for every limit: the chunks are in order, do not overlap, start and end on a line, hold every
# word once, keep the limit (a chunk above it is a single line), and are cut between blocks
@pytest.mark.parametrize("words", [400, 60, 25, 10, 3])
def test_split_blocks_keeps_every_word(words):
    found = split_blocks(FUNCTIONS, 0, len(FUNCTIONS), words)
    assert " ".join(FUNCTIONS[s:e] for s, e in found).split() == FUNCTIONS.split()
    for i, (start, end) in enumerate(found):
        piece = FUNCTIONS[start:end]
        assert piece == piece.strip() and piece
        assert start == 0 or FUNCTIONS[:start].rstrip(" \t").endswith("\n")
        assert end == len(FUNCTIONS.rstrip()) or FUNCTIONS[end:].lstrip(" \t").startswith("\n")
        assert len(piece.split()) <= words or "\n" not in piece
        if i > 0:
            assert found[i - 1][1] < start
