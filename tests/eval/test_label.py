# the plain text search of the label tool: it ignores capitals and accents,
# and the positions it gives are positions in the real text
import time
from pathlib import Path

import pytest

from rag_fs.eval import label
from rag_fs.eval.label import Match, around, find_text, fold, search_documents
from rag_fs.models import Document


# capitals, accents and the final sigma do not matter
@pytest.mark.parametrize("text, expected", [
    ("Θέρμανση", "θερμανση"),
    ("ΤΟΥΣ τους", "τουσ τουσ"),
    ("ΐ ΰ ϊ Ά Ώ", "ι υ ι α ω"),
    ("Café NAÏVE", "cafe naive"),
    ("x = 17:00\r\n\t[ok]", "x = 17:00\r\n\t[ok]"),
    ("", ""),
])
def test_fold(text, expected):
    assert fold(text) == expected


# one letter in, one letter out: else every position after it would be wrong
@pytest.mark.parametrize("text", [
    "ﬁ … ½ ™ ß İ 😀", "e\u0301 α\u0301 loose accents", "\u0301", "".join(map(chr, range(0xD800))),
], ids=["symbols", "loose accents", "only an accent", "every letter"])
def test_fold_keeps_the_length(text):
    assert len(fold(text)) == len(text)


# the corpus has 67 million letters, so fold cannot look at them one by one
def test_fold_is_fast():
    text = "Η θέρμανση ανάβει στις 17:00. " * 300_000
    start = time.perf_counter()
    fold(text)
    assert time.perf_counter() - start < 2


def found(text, words):
    return [text[start:end] for start, end in find_text(fold(text), words)]


# every place is found, and the positions cut the right piece of the real text
@pytest.mark.parametrize("text, words, expected", [
    ("Η θέρμανση ανάβει. Η ΘΕΡΜΑΝΣΗ σβήνει.", "θερμανση", ["θέρμανση", "ΘΕΡΜΑΝΣΗ"]),
    ("Η θέρμανση ανάβει", "ΘΈΡΜΑΝΣΗ", ["θέρμανση"]),
    ("e\u0301 … ﬁ ½ ™ 😀 ο Μάιος", "μαιος", ["Μάιος"]),
    ("the heating", "heat", ["heat"]),
    ("heat", "heat", ["heat"]),
    ("aaaa", "aa", ["aa", "aa"]),
    ("nothing here", "heat", []),
])
def test_find_text(text, words, expected):
    assert found(text, words) == expected


# a pdf cuts a sentence anywhere, so a space in the words is any space in the text
@pytest.mark.parametrize("gap", [" ", "\n", "   ", "\r\n\t", "\u00a0"])
@pytest.mark.parametrize("words", ["turns on", "  turns   on "])
def test_find_text_over_lines(gap, words):
    assert found(f"it turns{gap}on at 17:00", words) == [f"turns{gap}on"]


def test_find_text_needs_the_space():
    assert found("it turnson", "turns on") == []


# the words are text, not a pattern
@pytest.mark.parametrize("words", ["C++", "f(x)", "a.b", "[1]", "$5", "a|b", "\\d", "what?"])
def test_find_text_takes_symbols_as_they_are(words):
    assert found(f"axb 7 {words} end", words) == [words]


# no words, no results (and not a result at every letter)
@pytest.mark.parametrize("words", ["", "  ", "\n"])
def test_find_text_without_words(words):
    assert found("some text", words) == []


# ---------- search in all the files ----------

def doc(name, text, sha=None):
    return Document(Path(name), "root_1", ".txt", text, 0.0, "prose", "ok", sha or name)


def search(docs, words, **options):
    return list(search_documents(docs, [fold(d.raw_text) for d in docs], words, **options))


# every match knows its file, and its positions cut the real text of that file
def test_search_documents():
    docs = [doc("a.txt", "Η ΘΕΡΜΑΝΣΗ ανάβει"), doc("b.txt", "nothing"), doc("c.txt", "… θέρμανση, θερμανση")]
    matches = search(docs, "Θέρμανση")
    assert matches == [Match(docs[0], 2, 10), Match(docs[2], 2, 10), Match(docs[2], 12, 20)]
    assert [m.document.raw_text[m.start:m.end] for m in matches] == ["ΘΕΡΜΑΝΣΗ", "θέρμανση", "θερμανση"]


# a word like "the" is thousands of times in one file, and would hide all the others
@pytest.mark.parametrize("options, expected", [({}, 3), ({"per_file": 1}, 1), ({"per_file": 100}, 5)])
def test_search_documents_takes_a_few_from_each_file(options, expected):
    docs = [doc("a.txt", "the " * 5), doc("b.txt", "the " * 5)]
    matches = search(docs, "the", **options)
    assert [m.document.file_path.name for m in matches] == ["a.txt"] * expected + ["b.txt"] * expected
    assert [m.start for m in matches[:expected]] == [0, 4, 8, 12, 16][:expected]


# the same file in two folders is shown once, but the same text or the same name is not the same file
def test_search_documents_shows_a_copy_once():
    docs = [doc("a.txt", "heat", "1"), doc("old/a.txt", "heat", "1"), doc("b.txt", "heat", "2"), doc("c/a.txt", "heat", "3")]
    assert [m.document.file_path.as_posix() for m in search(docs, "heat")] == ["a.txt", "b.txt", "c/a.txt"]


# the next file is searched only when someone asks for more
def test_search_documents_stops_when_we_stop(monkeypatch):
    searched = []
    def counted(folded, words):
        searched.append(folded)
        return find_text(folded, words)
    monkeypatch.setattr(label, "find_text", counted)
    docs = [doc(f"{i}.txt", f"heat {i}") for i in range(50)]
    matches = iter(search_documents(docs, [d.raw_text for d in docs], "heat"))
    assert (next(matches).document, next(matches).document) == (docs[0], docs[1])
    assert len(searched) == 2


@pytest.mark.parametrize("docs, words", [([], "heat"), ([doc("a.txt", "")], "heat"), ([doc("a.txt", "heat")], " ")])
def test_search_documents_without_results(docs, words):
    assert search(docs, words) == []


# ---------- the text around a match ----------

A, B = "aaaa " * 50, " bbbb" * 50


# the match is marked, no word is cut, and the dots say that the text goes on
@pytest.mark.parametrize("width", [10, 12])
@pytest.mark.parametrize("before, after, expected", [
    (A, B, "...aaaa aaaa <<<HIT>>> bbbb bbbb..."),
    ("", B, "<<<HIT>>> bbbb bbbb..."),
    (A, "", "...aaaa aaaa <<<HIT>>>"),
    ("the ", " is here", "the <<<HIT>>> is here"),
    ("", "", "<<<HIT>>>"),
])
def test_around(before, after, expected, width):
    text = before + "HIT" + after
    assert around(text, len(before), len(before) + 3, width) == expected


# everything is on one line, and the spaces next to the match stay
@pytest.mark.parametrize("text, match, expected", [
    ("the\n\n  heating\r\n\tturns on", "heating", "the <<<heating>>> turns on"),
    ("it turns\non at 17:00", "turns\non", "it <<<turns on>>> at 17:00"),
])
def test_around_is_one_line(text, match, expected):
    start = text.index(match)
    assert around(text, start, start + len(match)) == expected


# without a width there are 100 letters on each side: 20 of these words
def test_around_default_width():
    assert around(A + "HIT" + B, 250, 253) == "..." + "aaaa " * 20 + "<<<HIT>>>" + " bbbb" * 20 + "..."
