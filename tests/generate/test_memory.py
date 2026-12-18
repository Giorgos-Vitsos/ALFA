"""The last questions of a conversation, so that a follow-up like "and where?" is understood (D167).

Memory(turns, max_chars)
    Keeps the last `turns` questions with their answers. 0 keeps nothing.

remember(question, answer)
    The answer is kept short: without the [1] marks (they point to old sources), in one line,
    cut between two words after max_chars characters.

search_text(question) -> text
    The old questions and then the new one, so the search finds what "there" or "it" means.

clear()
    Forgets the conversation, for a new subject.
"""
import pytest

from helpers.cases import cases
from rag_fs.generate.memory import Memory, short_answer


def test_new_memory_is_empty():
    memory = Memory(turns=2, max_chars=100)
    assert memory.past == []
    assert memory.search_text("πότε πήγα;") == "πότε πήγα;"


def test_remembers_the_question_and_the_answer():
    memory = Memory(turns=2, max_chars=100)
    memory.remember("  πότε πήγα στον κτηνίατρο;\n", "Στις 26/11.")
    assert memory.past == [("πότε πήγα στον κτηνίατρο;", "Στις 26/11.")]


def test_only_the_last_ones_are_kept():
    memory = Memory(turns=2, max_chars=100)
    for number in range(1, 5):
        memory.remember(f"question {number}", f"answer {number}")
    assert memory.past == [("question 3", "answer 3"), ("question 4", "answer 4")]


def test_zero_turns_remembers_nothing():
    memory = Memory(turns=0, max_chars=100)
    memory.remember("πότε πήγα στον κτηνίατρο;", "Στις 26/11.")
    assert memory.past == []
    assert memory.search_text("and where?") == "and where?"


def test_search_has_the_old_questions_first():
    memory = Memory(turns=2, max_chars=100)
    memory.remember("πότε πήγα στον κτηνίατρο;", "Στις 26/11.")
    memory.remember("and how much did I pay?", "118 €.")
    assert memory.search_text("what did I buy?") == "πότε πήγα στον κτηνίατρο; and how much did I pay? what did I buy?"


def test_answers_are_not_searched():
    # an answer is long and full of other words, the questions say the subject
    memory = Memory(turns=2, max_chars=100)
    memory.remember("πότε πήγα στον κτηνίατρο;", "Στις 26/11, μαζί με το συμβόλαιο του internet.")
    assert "internet" not in memory.search_text("and where?")


def test_clear_forgets_everything():
    memory = Memory(turns=2, max_chars=100)
    memory.remember("πότε πήγα στον κτηνίατρο;", "Στις 26/11.")
    memory.clear()
    assert memory.past == []
    assert memory.search_text("what is the wifi password") == "what is the wifi password"


def test_after_clear_it_remembers_again():
    memory = Memory(turns=2, max_chars=100)
    memory.remember("old", "old answer")
    memory.clear()
    memory.remember("new", "new answer")
    assert memory.past == [("new", "new answer")]


def test_empty_answer_is_kept():
    # no LLM, or the LLM failed: the question still helps the next search
    memory = Memory(turns=2, max_chars=100)
    memory.remember("πότε πήγα στον κτηνίατρο;", "")
    assert memory.past == [("πότε πήγα στον κτηνίατρο;", "")]
    assert memory.search_text("and where?") == "πότε πήγα στον κτηνίατρο; and where?"


def test_memory_does_not_change_what_it_gave():
    memory = Memory(turns=2, max_chars=100)
    memory.remember("a", "b")
    given = memory.past
    memory.remember("c", "d")
    memory.clear()
    assert given == [("a", "b")]


# ---------- the short answer ----------

@cases("answer, expected", {
    "one mark": ("Στις 26/11 [1].", "Στις 26/11."),
    "marks together": ("118 € [1][3].", "118 €."),
    "a list of numbers": ("Στην είσοδο [1, 2] και αύριο [ 4 ].", "Στην είσοδο και αύριο."),
    "lines become one": ("Πλήρωσες:\n*   Τροφές: 6 €\n\n*   Φάρμακα: 112 €", "Πλήρωσες: * Τροφές: 6 € * Φάρμακα: 112 €"),
    "numbers without brackets stay": ("Πλήρωσες 118 € (2 πράγματα) στις 26-11-2026.", "Πλήρωσες 118 € (2 πράγματα) στις 26-11-2026."),
    "brackets without a number stay": ("Το [x] και το [] μένουν.", "Το [x] και το [] μένουν."),
    "empty": ("", ""),
    "only spaces": ("  \n ", ""),
})
def test_answer_is_cleaned(answer, expected):
    assert short_answer(answer, 1000) == expected


def test_short_answer_is_not_cut():
    assert short_answer("ένα δύο τρία", 12) == "ένα δύο τρία"


def test_long_answer_is_cut_between_words():
    cut = short_answer("ένα δύο τρία τέσσερα", 10)
    assert cut == "ένα δύο …"


def test_one_long_word_is_cut_where_it_must():
    assert short_answer("αααααααααα", 4) == "αααα …"


def test_cut_is_counted_after_the_marks_are_removed():
    assert short_answer("ένα [1] δύο [2]", 7) == "ένα δύο"


def test_cut_never_gives_more_than_the_limit():
    text = " ".join(f"λέξη{n}" for n in range(300))
    for limit in (1, 5, 37, 100, 999):
        assert len(short_answer(text, limit).removesuffix(" …")) <= limit


def test_memory_keeps_answers_short():
    memory = Memory(turns=2, max_chars=10)
    memory.remember("q", "ένα δύο τρία τέσσερα [1]")
    assert memory.past == [("q", "ένα δύο …")]


def test_cut_keeps_a_word_that_ends_at_the_limit():
    assert short_answer("ένα δύο τρία", 7) == "ένα δύο …"
