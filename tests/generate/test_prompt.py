"""The messages that the LLM gets: the rules, the sources and the question.

reading_order(sources) -> sources
    The best ones at the two ends and the worst in the middle: 1 3 5 ... 6 4 2. Models read the start and the
    end of a long text with more attention than the middle. The numbers of the sources do not change.

source_block(source) -> text
    <source id="1" file="home/bills.txt" modified="2024-10-31">
    the text of the source
    </source>
    modified is the day the file was last changed, in local time. It is left out when it is not known (None or 0).

build_messages(question, sources, past=[]) -> [{"role": "system", "content": rules}, {"role": "user", "content": ...}]
    The user message has the earlier conversation (if any), the sources in reading order and then the question,
    with an empty line between them.
"""
from datetime import datetime
from pathlib import Path

import pytest

from helpers.cases import cases
from rag_fs.generate.prompt import RULES, build_messages, reading_order, source_block
from rag_fs.models import Source


def source(number, text="text", path="notes.txt"):
    return Source(number=number, file_path=Path(path), char_start=0, char_end=len(text), text=text)


def numbers(sources):
    return [one.number for one in sources]


# ---------- the order ----------

@cases("count, expected", {
    "nothing": (0, []),
    "one": (1, [1]),
    "two": (2, [1, 2]),
    "three": (3, [1, 3, 2]),
    "five": (5, [1, 3, 5, 4, 2]),
    "ten": (10, [1, 3, 5, 7, 9, 10, 8, 6, 4, 2]),
})
def test_best_sources_are_at_the_ends(count, expected):
    assert numbers(reading_order([source(i + 1) for i in range(count)])) == expected


def test_reading_order_does_not_change_its_input():
    sources = [source(1), source(2), source(3)]
    reading_order(sources)
    assert numbers(sources) == [1, 2, 3]


# ---------- one source ----------

def test_block_has_the_number_the_file_and_the_text():
    block = source_block(source(3, "Ρεύμα: 64 €\nΝερό: 20 €", "home/έξοδα_2026.xlsx"))
    assert block == '<source id="3" file="home/έξοδα_2026.xlsx">\nΡεύμα: 64 €\nΝερό: 20 €\n</source>'


@cases("text", {"empty": "", "only spaces": " \n "})
def test_file_without_text_says_so(text):
    # an image without words is found by its name, an empty block would look like a mistake
    assert source_block(source(1, text, "photos/cat.jpg")) == (
        '<source id="1" file="photos/cat.jpg">\n(no text in this file)\n</source>')


# ---------- when the file was changed ----------

# a day and time of the clock of this computer, as the file system gives it
def seconds(*when):
    return datetime(*when).timestamp()


def dated(modified):
    return Source(number=1, file_path=Path("home/bills.txt"), char_start=0, char_end=4, text="64 €", last_modified=modified)


@cases("when, day", {
    "noon": ((2024, 10, 31, 12, 0), "2024-10-31"),
    "one digit": ((2023, 2, 6, 9, 5), "2023-02-06"),
    "just after midnight": ((2024, 10, 31, 0, 10), "2024-10-31"),
    "just before midnight": ((2024, 10, 31, 23, 50), "2024-10-31"),
    "summer time": ((2024, 7, 15, 0, 10), "2024-07-15"),
    "leap day": ((2024, 2, 29, 18, 0), "2024-02-29"),
    "old file": ((1997, 7, 2, 11, 59), "1997-07-02"),
})
def test_block_has_the_day_the_file_was_changed(when, day):
    assert source_block(dated(seconds(*when))) == f'<source id="1" file="home/bills.txt" modified="{day}">\n64 €\n</source>'


@cases("modified", {"not given": None, "zero": 0.0})
def test_unknown_day_is_left_out(modified):
    # 0 would be shown as 1970-01-01, and the LLM would believe it
    assert source_block(dated(modified)) == '<source id="1" file="home/bills.txt">\n64 €\n</source>'


def test_file_without_text_still_has_its_day():
    photo = Source(1, Path("photos/cat.jpg"), 0, 0, "", last_modified=seconds(2021, 2, 13, 12, 0))
    assert source_block(photo) == '<source id="1" file="photos/cat.jpg" modified="2021-02-13">\n(no text in this file)\n</source>'


def test_rules_explain_the_day():
    # without a rule, the LLM may take it for the day of a bill or an exam
    assert "modified" in RULES


# ---------- all the messages ----------

def test_first_the_rules_then_the_sources_with_the_question():
    system, user = build_messages("πόσο ήταν το ρεύμα;", [source(1)])
    assert system == {"role": "system", "content": RULES}
    assert user["role"] == "user"


def test_question_is_after_the_sources():
    sources = [source(1, "first"), source(2, "second"), source(3, "third")]
    content = build_messages("  πόσο ήταν το ρεύμα;\n", sources)[1]["content"]
    blocks = [source_block(sources[0]), source_block(sources[2]), source_block(sources[1])]
    assert content == "\n\n".join(blocks + ["Question: πόσο ήταν το ρεύμα;"])


def test_text_with_special_characters_stays_as_it_is():
    # code and formulas are full of these, and the text must reach the LLM without changes
    text = 'f"{x}" % {0} \\n $HOME {question} <b>'
    assert text in build_messages("what is {0}?", [source(1, text)])[1]["content"]


@cases("question, count", {
    "empty question": ("", 1),
    "question of spaces": ("  \n", 1),
    "no sources": ("πόσο ήταν;", 0),
})
def test_nothing_to_ask_is_refused(question, count):
    # without sources the LLM would answer from its own memory
    with pytest.raises(ValueError):
        build_messages(question, [source(i + 1) for i in range(count)])


def test_rules_show_how_to_cite():
    assert "[1]" in RULES


# ---------- the conversation before (D167) ----------

def test_conversation_goes_before_the_sources():
    past = [("πότε πήγα στον κτηνίατρο;", "Στις 26/11."), ("and how much?", "118 €.")]
    content = build_messages("and where?", [source(1, "first")], past)[1]["content"]
    assert content == ("Earlier in this conversation:\n"
                       "Question: πότε πήγα στον κτηνίατρο;\nAnswer: Στις 26/11.\n"
                       "Question: and how much?\nAnswer: 118 €.\n\n"
                       + source_block(source(1, "first")) + "\n\nQuestion: and where?")


def test_old_question_without_answer():
    content = build_messages("and where?", [source(1)], [("πότε πήγα;", "")])[1]["content"]
    assert content.startswith("Earlier in this conversation:\nQuestion: πότε πήγα;\nAnswer: (no answer)\n\n")


def test_no_conversation_changes_nothing():
    sources = [source(1, "first"), source(2, "second")]
    assert build_messages("πόσο;", sources, []) == build_messages("πόσο;", sources)


def test_rules_say_the_facts_come_from_the_sources():
    # an old answer can be wrong, so it only helps to understand the question
    assert "earlier conversation" in RULES.lower()
