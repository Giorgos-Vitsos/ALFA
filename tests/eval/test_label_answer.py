# from the word we searched to the answer: its sentence, or the words the user typed
import pytest

from rag_fs.eval.label import find_answer, sentence_around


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
