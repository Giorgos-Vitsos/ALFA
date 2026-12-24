# the parts of alfa label that need no keyboard: the plain text search (it ignores capitals and accents, and the positions
# it gives are positions in the real text), the answer, the saved questions, and which topics are dev or test
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from rag_fs.eval import label
from rag_fs.eval.label import (
    around, find_answer, find_text, fold, load_queries, make_span, Match, next_qid, search_documents, sentence_around,
    split_topics,
)
from rag_fs.models import Document, GoldSpan, Query, save_jsonl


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


# ---------- from the word we searched to the answer: its sentence, or the words the user typed ----------

def sentence(text, word):
    start = text.index(word)
    left, right = sentence_around(text, start, start + len(word))
    return text[left:right]


# a sentence ends at a . ! ? ; with a space after it, or at the end of the line
@pytest.mark.parametrize("text, expected", [
    ("It is cold. The heating is on. Bye.", "The heating is on."),
    ("Is it cold? The heating is on! Bye.", "The heating is on!"),
    ("Κρύο; The heating ανάβει; Ναι.", "The heating ανάβει;"),
    ("The heating is on", "The heating is on"),
    ("heating", "heating"),
    ("Title\nThe heating is on\nBye", "The heating is on"),
    ("A title\nIt is cold. The heating is on. Bye.\nEnd", "The heating is on."),
    ("a. b.\n\n    heating = True  \n\nc", "heating = True"),
    ("One.   The heating is on.   Two.", "The heating is on."),
    ("It is cold. At 17.30 in v2.1 the heating is on", "At 17.30 in v2.1 the heating is on"),
    ("day;hour;heating;17:00\n1;2;3;4", "day;hour;heating;17:00"),
    ("A. B. C. The heating is on. D. E.", "The heating is on."),
])
def test_sentence_around(text, expected):
    assert sentence(text, "heating") == expected


# the words we searched can be over two lines or two sentences: all of them stay in
@pytest.mark.parametrize("words, expected", [
    ("heating turns\non", "The heating turns\non at 17:00."),
    ("cold. The heating", "It is cold. The heating turns"),
])
def test_sentence_around_a_long_match(words, expected):
    assert sentence("Hi! It is cold. The heating turns\non at 17:00. Bye.", words) == expected


def answer(text, word, typed, **options):
    start = text.index(word)
    place = find_answer(text, start, start + len(word), typed, **options)
    return place if place is None else (place[0], text[place[0]:place[1]])


# the positions are positions in the whole text, also for a match far from the start
@pytest.mark.parametrize("before", ["", "x. " * 2000])
@pytest.mark.parametrize("typed, expected", [
    ("17:00", "17:00"),
    ("στις 17:00", "στις 17:00"),
    ("αναβει ΣΤΙΣ", "ανάβει στις"),
    ("", "Η θέρμανση ανάβει στις 17:00."),
    ("  ", "Η θέρμανση ανάβει στις 17:00."),
])
def test_find_answer(before, typed, expected):
    text = before + "Κρύο. Η θέρμανση ανάβει στις 17:00. Τέλος."
    assert answer(text, "θέρμανση", typed) == (text.index(expected), expected)


# the answer can be in the sentence before or after, and the nearest one is taken
@pytest.mark.parametrize("text, expected", [
    ("Starts at 17:00.\nThe heating.", 10),
    ("The heating.\nStarts at 17:00.", 23),
    ("17:00 and a long text here, the heating 17:00", 40),
    ("at 17:00 heating and a long text here 17:00", 3),
])
def test_find_answer_takes_the_nearest(text, expected):
    assert answer(text, "heating", "17:00") == (expected, "17:00")


# words that are not there, or are too far away, give nothing
def test_find_answer_not_there():
    assert answer("the heating is on", "heating", "17:00") is None
    assert answer("heating" + " " * 1100 + "17:00", "heating", "17:00") is None
    assert answer("17:00" + " " * 1100 + "heating", "heating", "17:00") is None
    assert answer("heating" + " " * 30 + "17:00", "heating", "17:00", near=20) is None
    assert answer("heating" + " " * 900 + "17:00", "heating", "17:00") == (907, "17:00")


# ---------- saving: the questions are written by hand, so saving one must never lose the others ----------

def saved_query(qid, text="When does the heating turn on?", **fields):
    span = GoldSpan(Path("notes/a.txt"), 2, 10, text="ΘΕΡΜΑΝΣΗ", sha256="abc")
    return Query(qid, "t01", "prose", "", text, [span], "giorgos", **fields)


# the span keeps the file, the place, the hash and the real text of the answer
def test_make_span():
    doc = Document(Path("notes/a.txt"), "root_1", ".txt", "Η ΘΕΡΜΑΝΣΗ\nανάβει", 0.0, "prose", "ok", "abc")
    assert make_span(Match(doc, 2, 17)) == GoldSpan(
        file_path=Path("notes/a.txt"), char_start=2, char_end=17, text="ΘΕΡΜΑΝΣΗ\nανάβει", sha256="abc")


# a number is never given twice, also when a question was deleted or the order changed
@pytest.mark.parametrize("used, expected", [
    ([], "q001"),
    (["q001"], "q002"),
    (["q001", "q003"], "q004"),
    (["q003", "q001"], "q004"),
    (["q009"], "q010"),
    (["q099"], "q100"),
    (["q999", "q1000"], "q1001"),
])
def test_next_qid(used, expected):
    assert next_qid([saved_query(qid) for qid in used]) == expected


def test_save_and_load(tmp_path):
    path = tmp_path / "queries.jsonl"
    queries = [saved_query("q001", language="en", created="2026-12-20"), saved_query("q002", "Πότε ανάβει η θέρμανση;", language="el")]
    save_jsonl(queries, path)
    assert load_queries(path) == queries
    save_jsonl(queries[1:], path)
    assert load_queries(path) == queries[1:]


# the first question: there is no file yet, and maybe no folder
@pytest.mark.parametrize("kind", [Path, str])
def test_the_first_question(tmp_path, kind):
    path = kind(tmp_path / "data" / "new" / "queries.jsonl")
    assert load_queries(path) == []
    save_jsonl([saved_query("q001")], path)
    assert load_queries(path) == [saved_query("q001")]


# if the save stops in the middle, the old file is still there, whole
def test_a_save_that_fails_keeps_the_old_file(tmp_path):
    path = tmp_path / "queries.jsonl"
    save_jsonl([saved_query("q001"), saved_query("q002")], path)
    before = path.read_bytes()
    with pytest.raises(TypeError):
        save_jsonl([saved_query("q001"), saved_query("q002", language=object())], path)
    assert path.read_bytes() == before


# a broken file is an error: if it looked empty, the next save would delete everything
@pytest.mark.parametrize("broken", ['{"qid": "q001", "topic', "hello", '{"qid": "q001"}'])
def test_a_broken_file_is_not_an_empty_file(tmp_path, broken):
    path = tmp_path / "queries.jsonl"
    path.write_text(broken, encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_queries(path)


# nothing else is left in the folder
def test_save_leaves_only_the_questions(tmp_path):
    for _ in range(2):
        save_jsonl([saved_query("q001")], tmp_path / "queries.jsonl")
    assert [p.name for p in tmp_path.iterdir()] == ["queries.jsonl"]


# ---------- dev and test ----------

# From every fourtopics, in the order they were written, a random one is dev. A topic is never in both.
# A question that has a split keeps it for ever, or the final numbers would come from questions we have already looked at.

def topic_query(topic, kind="prose", split=""):
    span = GoldSpan(Path("a.txt"), 0, 4, text="text", sha256="abc")
    return Query(f"q-{topic}-{kind}", topic, kind, split, f"{kind} of {topic}", [span], "maria")


def topics(first, last):
    return [topic_query(f"t{i:02d}", kind) for i in range(first, last + 1) for kind in ("prose", "lexical", "structured")]


# topic -> its split; it fails when a topic is in both, or has a question without a split
def splits(queries):
    found = {}
    for q in queries:
        assert q.split in ("dev", "test"), q.qid
        assert found.setdefault(q.topic_id, q.split) == q.split, f"{q.topic_id} is in both"
    return found


def split(queries, seed=14):
    split_topics(queries, seed)
    return splits(queries)


@pytest.mark.parametrize("seed", range(20))
def test_one_topic_of_every_four_is_dev(seed):
    found = list(split(topics(1, 12), seed).values())
    assert [found[i:i + 4].count("dev") for i in (0, 4, 8)] == [1, 1, 1]


# 1, 2 or 3 topics are left at the end
@pytest.mark.parametrize("last", [5, 6, 7])
def test_the_topics_that_are_left(last):
    left = [list(split(topics(1, last), seed).values())[4:].count("dev") for seed in range(60)]
    assert set(left) == {0, 1}


# no place in the four is preferred: each topic is dev in about 100 of 400 seeds
def test_the_choice_is_random():
    times = dict.fromkeys([f"t{i:02d}" for i in range(1, 9)], 0)
    for seed in range(400):
        for topic, name in split(topics(1, 8), seed).items():
            times[topic] += name == "dev"
    assert all(60 < count < 140 for count in times.values()), times


# or the split would follow a pattern, for example always the third of the four
def test_every_four_has_its_own_choice():
    found = [list(split(topics(1, 8), seed).values()) for seed in range(30)]
    assert any(names[:4] != names[4:] for names in found)


def test_same_seed_same_split():
    assert split(topics(1, 40), 14) == split(topics(1, 40), 14)
    assert split(topics(1, 40), 14) != split(topics(1, 40), 15)


# a question can be written later for an older topic
def test_questions_of_a_topic_far_from_each_other():
    queries = topics(1, 8)
    queries = queries[::3] + queries[1::3] + queries[2::3]
    assert list(split(queries).values()).count("dev") == 2


# t100 is after t99, not after t10
def test_topics_are_in_the_order_they_were_written():
    found = list(split(topics(97, 104)).values())
    assert [found[:4].count("dev"), found[4:].count("dev")] == [1, 1]


def test_only_the_split_changes():
    queries = topics(1, 8)
    before = deepcopy(queries)
    split_topics(queries, 14)
    assert [replace(q, split="") for q in queries] == before


# ---------- there is a split already ----------

@pytest.mark.parametrize("seed", range(10))
def test_second_time_changes_nothing(seed):
    queries = topics(1, 10)
    first = split(queries, 14)
    assert split(queries, seed) == first


@pytest.mark.parametrize("name", ["dev", "test"])
@pytest.mark.parametrize("seed", range(5))
def test_new_question_goes_with_its_topic(name, seed):
    queries = [topic_query("t01", split=name), topic_query("t01", "lexical")]
    assert split(queries, seed) == {"t01": name}


@pytest.mark.parametrize("seed", range(10))
def test_new_topics_are_split_on_their_own(seed):
    queries = topics(1, 6)
    first = split(queries, 14)
    queries += topics(7, 14)
    found = split(queries, seed)
    assert {topic: found[topic] for topic in first} == first
    new = [name for topic, name in found.items() if topic not in first]
    assert [new[:4].count("dev"), new[4:].count("dev")] == [1, 1]


def test_split_no_questions():
    queries = []
    split_topics(queries, 14)
    assert queries == []
