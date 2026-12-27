"""Greeklish with general word lists, so it works even when the files have few Greek words (D168).

GeneralWords(greek, english)
    Two lists {word: how many times}. Greek words are found by their sound like in the files, and keep their
    accents to be shown. An English word is "common" if it is in the first COMMON_ENGLISH by count.

question_language(question, lookup, general) -> "greeklish" | "english" | "unknown"
    Votes of the latin words: greeklish small words (pou, einai, den) and words that sound like a Greek word
    and are not English at all vote greeklish; English small words (the, which) and common English words
    without a Greek sound vote english. A word that can be both does not vote.

greek_question(question, lookup, general)
    For the search: in a greeklish question the words become Greek, the small ones go, common English words
    stay (file, project). An English question stays as it is. Unknown: as without the lists.

greek_sentence(question, lookup, general)
    For the LLM: all the words of a greeklish question become Greek, also the small ones, with accents and
    with the punctuation. At the start of the question pote/pou/pws are the question words.
    Any other question stays as it is.
"""
from pathlib import Path

import pytest

from helpers.cases import cases
from rag_fs.index.greeklish import (COMMON_ENGLISH, GeneralWords, GreeklishLookup, expand_query, fits, general_words, greek_question,
                                    greek_sentence, load_wordlist, question_language)

GREEK = {"να": 9000, "δεν": 5000, "για": 4000, "στην": 3000, "στον": 2900, "και": 8000, "είναι": 5200, "το": 7000,
         "ποια": 900, "πια": 600, "που": 3500, "πού": 800, "πότε": 300, "ποτέ": 700, "πώς": 900, "πως": 1200,
         "αλλά": 2500, "σε": 3000, "ποιο": 500, "η": 6000, "τι": 4500, "με": 3000,
         "έκλεισα": 40, "καράβι": 60, "θυμάμαι": 300, "μέρα": 1500, "πήγα": 400, "κτηνίατρο": 5, "φίλε": 2000,
         "πας": 1800, "ιδέα": 700, "συμβόλαιο": 30, "ώρα": 1600, "ανάβει": 20, "θέρμανση": 8, "Μέρα": 50,
         "μερα": 3, "κάνω": 900, "τα": 4000, "πόσο": 1000, "πληρώνω": 15, "γυμναστήριο": 12}
COMMON = {"you": 2000, "the": 1900, "which": 900, "has": 850, "file": 700, "is": 1800, "what": 1700, "pass": 600,
          "idea": 650, "project": 500, "mass": 450, "two": 440, "san": 430, "h": 420}
RARE = {"den": 5, "python": 3, "install": 4, "contract": 2}
# the common words first, then enough other words to push the rare ones out of the first COMMON_ENGLISH
ENGLISH = {**{w: n * 10**6 for w, n in COMMON.items()}, **{f"other{n}": 10**5 for n in range(COMMON_ENGLISH)}, **RARE}


@pytest.fixture(scope="module")
def general():
    return GeneralWords(GREEK, ENGLISH)


@pytest.fixture(scope="module")
def empty():  # files without any Greek word
    return GreeklishLookup({"report": 40, "file": 90, "project": 30, "python": 12})


# ---------- the lists ----------

def test_greek_words_are_found_by_sound(general):
    assert general.to_greek("karavi") == "καραβι"
    assert general.to_greek("thimame") == "θυμαμαι"
    assert general.to_greek("ktiniatro") == "κτηνιατρο"


def test_the_most_common_sound_wins(general):
    assert general.to_greek("pia") == "ποια"  # ποια 900, πια 600


def test_unknown_sound(general):
    assert general.to_greek("xyzqw") is None
    assert general.to_greek("") is None


def test_greek_word_is_not_looked_up(general):
    assert general.to_greek("καράβι") is None


def test_accents_are_kept_for_showing(general):
    assert general.display["καραβι"] == "καράβι"
    assert general.display["θυμαμαι"] == "θυμάμαι"


def test_forms_with_and_without_accents_are_counted_together(general):
    # μέρα 1500, Μέρα 50, μερα 3: one word, shown as the most common form
    assert general.count["μερα"] == 1553
    assert general.display["μερα"] == "μέρα"


def test_words_that_differ_only_in_the_accent_are_one(general):
    assert general.count["ποτε"] == 1000
    assert general.display["ποτε"] == "ποτέ"  # the more common one


def test_common_english(general):
    assert general.common_english("file") and general.common_english("the")
    assert not general.common_english("karavi")


def test_rare_english_is_not_common():
    english = {f"w{n}": 10**6 - n for n in range(COMMON_ENGLISH + 10)}
    english["den"] = 1
    general = GeneralWords({}, english)
    assert general.is_english("den") and not general.common_english("den")
    assert general.common_english("w0") and not general.common_english(f"w{COMMON_ENGLISH + 5}")


def test_latin_words_in_the_greek_list_are_skipped():
    general = GeneralWords({"ok": 500, "καλά": 100}, {})
    assert "ok" not in general.count and general.count == {"καλα": 100}


# ---------- reading a list ----------

def test_read_a_list(tmp_path):
    path = tmp_path / "list.txt"
    path.write_text("να 9569246\nκαράβι 60\n\nbroken line here\nnonumber x\nκαράβι 5\n", encoding="utf-8")
    assert load_wordlist(path) == {"να": 9569246, "καράβι": 65}


def test_the_real_lists_are_in_the_package():
    general = general_words()
    assert len(general.count) > 30000 and len(general.english_rank) > 30000
    assert general.to_greek("karavi") == "καραβι" and general.display["καραβι"] == "καράβι"
    assert general.common_english("file") and not general.common_english("karavi")
    assert general_words() is general  # read once
    assert (Path(__file__).parents[2] / "src/rag_fs/index/wordlists/README.md").is_file()  # where they came from


# ---------- which language ----------

@cases("question, expected", {
    "greeklish with small words": ("ekleisa karavi alla den thimame gia pia mera", "greeklish"),
    "greeklish with an english word": ("se poio file einai to symvolaio", "greeklish"),
    "greeklish without small words": ("poso plirwnw gymnastirio", "greeklish"),
    "english": ("which file has the contract", "english"),
    "english question": ("what is the idea", "english"),
    "greek letters only": ("πότε πήγα στον κτηνίατρο", "unknown"),
    "nothing latin": ("C++ 2024", "unknown"),
    "empty": ("", "unknown"),
    "words of both": ("to", "unknown"),
    # they sound like μας and το, but they are common English words: no vote
    "english that sounds like a small greek word": ("mass", "unknown"),
    "two of them": ("two mass", "unknown"),
    "with an english word": ("project mass", "english"),
    "with a greeklish word": ("san karavi", "greeklish"),
    "one letter is the greek article": ("h", "greeklish"),
})
def test_language(general, empty, question, expected):
    assert question_language(question, empty, general) == expected


def test_language_does_not_depend_on_the_files(general):
    greek_files = GreeklishLookup({"καραβι": 500, "μερα": 300, "θυμαμαι": 20})
    question = "ekleisa karavi alla den thimame gia pia mera"
    assert question_language(question, greek_files, general) == question_language(
        question, GreeklishLookup({"report": 3}), general) == "greeklish"


# ---------- the question for the search ----------

@cases("question, expected", {
    "files without greek": ("ekleisa karavi alla den thimame gia pia mera", "έκλεισα καράβι θυμάμαι μέρα"),
    "common english stays": ("se poio file einai to symvolaio", "file συμβόλαιο"),
    "a word in no list stays": ("pws kanw install to python", "κάνω install python"),
    "punctuation goes like before": ("pote phga ston ktiniatro?", "πότε πήγα κτηνίατρο"),
    "english question stays": ("which file has the contract", "which file has the contract"),
    # den is a rare english word and a greek small word: in an english question it stays
    "english with a word that sounds greek": ("which den has the idea", "which den has the idea"),
    "greek stays": ("πότε πήγα στον κτηνίατρο", "πότε πήγα στον κτηνίατρο"),
    "only an english word that sounds small": ("mass", "mass"),
    "the same word in greeklish goes": ("san karavi", "καράβι"),
})
def test_search_question(general, empty, question, expected):
    assert greek_question(question, empty, general) == expected


def test_word_of_the_files_comes_first(general):
    # the files say how the user writes it, and the search can only find words that are in the files
    files = GreeklishLookup({"καραβια": 50})
    assert general.to_greek("karavia") is None
    assert greek_question("pou einai ta karavia", files, general) == "καραβια"


def test_files_win_over_the_list_for_the_same_sound(general):
    files = GreeklishLookup({"μαιρα": 9})  # same sound as μέρα, only this one is in the files
    assert greek_question("ti wra einai h mera", files, general) == "ώρα μαιρα"


def test_exact_sound_in_the_list_beats_a_near_one_in_the_files(general):
    # κτηνιατρειο only sounds near ktiniatro, κτηνίατρο is exact
    files = GreeklishLookup({"κτηνιατρειο": 7})
    assert greek_question("pote phga ston ktiniatro", files, general) == "πότε πήγα κτηνίατρο"


def test_near_sound_in_the_files_is_still_used(general):
    files = GreeklishLookup({"πανεπιστημιου": 60})
    assert greek_question("pou einai to panepistimio", files, general) == "πανεπιστημιου"


def test_unknown_language_works_like_without_the_lists(general):
    files = GreeklishLookup({"ιδεα": 5})
    question = "idea"  # english and greek at the same time, so no vote
    assert question_language(question, files, general) == "unknown"
    assert greek_question(question, files, general) == greek_question(question, files)


def test_unknown_language_keeps_the_common_english_words(general):
    files = GreeklishLookup({"ιδεα": 5})  # idea becomes ιδεα, and mass must not be lost with it
    assert greek_question("mass idea", files, general) == "mass ιδεα"


# without the lists: the question is greeklish, so all the small words go
def test_expand_keeps_the_common_english_words(general, empty):
    words = ["mass", "two", "h", "ths", "report"]
    assert expand_query(words, empty, None, general) == [["mass"], ["two"], ["report"]]
    assert expand_query(words, empty) == [["report"]]


def test_without_the_lists_nothing_changes(empty):
    assert greek_question("ekleisa karavi alla den thimame gia pia mera", empty) == "ekleisa karavi alla den thimame gia pia mera"


# ---------- the sentence for the LLM ----------

@cases("question, expected", {
    "the ship": ("ekleisa karavi alla den thimame gia pia mera", "έκλεισα καράβι αλλά δεν θυμάμαι για ποια μέρα"),
    "question word at the start": ("pote phga ston ktiniatro?", "πότε πήγα στον κτηνίατρο?"),
    "question word after a comma": ("oxi, pote phga ston ktiniatro", "oxi, πότε πήγα στον κτηνίατρο"),
    "small words that are also english": ("se poio file einai to symvolaio", "σε ποιο file είναι το συμβόλαιο"),
    "words in no list stay": ("pws kanw install to python", "πώς κάνω install το python"),
    "trailing question mark": ("pou einai to karavi;", "πού είναι το καράβι;"),
    "capitals and brackets": ("(Ti WRA anavei h thermansi)", "(τι ώρα ανάβει η θέρμανση)"),
    "greek letters stay": ("pote einai h συνέλευση", "πότε είναι η συνέλευση"),
    "numbers stay": ("poso plirwnw 2024", "πόσο πληρώνω 2024"),
})
def test_llm_sentence(general, empty, question, expected):
    assert greek_sentence(question, empty, general) == expected


def test_question_word_not_at_the_start_is_the_common_one(general, empty):
    # ποτέ is more common in the list, πότε only at the start of a question
    assert greek_sentence("den to ekana pote", empty, general) == "δεν το ekana ποτέ"


@cases("question", {
    "english": "which file has the contract",
    "english with a word that sounds greek": "which den has the idea",
    "greek": "πότε πήγα στον κτηνίατρο;",
    "unknown": "C++ 2024",
    "empty": "",
})
def test_other_questions_go_to_the_llm_as_they_are(general, empty, question):
    assert greek_sentence(question, empty, general) == question


def test_sentence_uses_the_words_of_the_files(general):
    files = GreeklishLookup({"καραβια": 50})
    assert greek_sentence("pou einai ta karavia", files, general) == "πού είναι τα καραβια"


# ---------- a word must have a length that can be the same word ----------

@cases("latin, greek, expected", {
    "same length": ("karavi", "καραβι", True),
    "two latin letters for one": ("thimame", "θυμαμαι", True),
    "two greek letters for one": ("bira", "μπυρα", True),
    "letters repeated": ("zzzzzz", "ζ", False),
    "far too short": ("aaaa", "α", False),
    "far too long": ("ab", "αβγδεζ", False),
})
def test_lengths_that_fit(latin, greek, expected):
    assert fits(latin, greek) == expected


def test_repeated_letters_are_not_greek():
    general = GeneralWords({"ζ": 100, "α": 500, "καράβι": 60}, {})
    assert general.to_greek("zzzzzz") is None and general.to_greek("aaaa") is None
    files = GreeklishLookup({"ζ": 4})
    assert question_language("zzzzzz", files, general) == "unknown"
    assert greek_sentence("zzzzzz", files, general) == "zzzzzz"
    assert greek_question("pou einai to zzzzzz", files, general) == "zzzzzz"
