# a question in greeklish becomes greek before the embedding (D139, D140): the model does not read greeklish
# the words are found by their sound among the words of the index, the most common first
import pytest

from helpers.cases import cases
from rag_fs.index.greeklish import GREEK_ONE, GreeklishLookup, greek_question


# words of the index: how many chunks have each one
VOCAB = {"μερα": 19, "μαιρα": 3, "παραδοση": 81, "παραδοσησ": 80, "εργασιασ": 30, "δεικτεσ": 41, "στατιστικη": 12,
         "σοκολατα": 4, "βιβλιοθηκη": 25, "πανεπιστημιου": 60, "νομιζω": 2, "συναρτηση": 33,
         "mera": 2, "java": 1385, "project": 2975, "pointers": 370, "c": 8075, "python": 631, "data": 900, "δατα": 1}


@pytest.fixture(scope="module")
def lookup():
    return GreeklishLookup(VOCAB)


def convert(text, vocab):
    return greek_question(text, GreeklishLookup(vocab))


# --- what stays as it was ---

@pytest.mark.parametrize("question", ["Πότε είναι η παράδοση της εργασίας;", "where is the java project", "python data",
                                      "ti einai oi pointers", "ti einai", "C++ 2024", "", "   ", "!!", "τι einai to java",
                                      "  Πότε   είναι\tη παράδοση; "])
def test_unchanged(lookup, question):
    assert greek_question(question, lookup) == question


# --- what becomes greek ---

CASES = {
    "the example of D139": ("poia mera einai h paradosh ths ergasias?", "μερα παραδοση εργασιας"),
    "one word": ("mera", "μερα"),
    "capitals": ("MERA Paradosh", "μερα παραδοση"),
    "question mark": ("paradosh?", "παραδοση"),
    "brackets": ("(mera)", "μερα"),
    "accent on a latin letter": ("parádosh", "παραδοση"),
    "many words": ("pou einai h vivliothiki tou panepistimiou", "βιβλιοθηκη πανεπιστημιου"),
    "a word that is not in the files stays": ("pws grafw mia synarthsh sthn python", "grafw συναρτηση python"),
    "two words, one not in the files": ("keik me sokolata", "keik σοκολατα"),
    # english words, names and code stay as they were written, with their capitals and symbols
    "a letter": ("deiktes sth C", "δεικτες C"),
    "symbols": ("paradosh C++", "παραδοση C++"),
    "english": ("paradosh tou Java project", "παραδοση Java project"),
    "a year": ("paradosh 2024", "παραδοση 2024"),
    "commas": ("paradosh, java!", "παραδοση java!"),
    "english that is more common than the greek": ("data", "data"),
    # greek words in the question stay as they are, also the small ones
    "greek and greeklish": ("Πότε είναι η paradosh", "Πότε είναι η παραδοση"),
    # the small words of greeklish go: they cannot be found by sound and the model does not need them
    "small words before": ("ti einai h mera", "μερα"),
    "one small word": ("h mera", "μερα"),
    "small word after": ("mera ths", "μερα"),
    "many small words": ("to na h mera", "μερα"),
    # a short form of a small word goes; one of a normal word becomes the word
    "short form": ("nmz", "νομιζω"),
    "short form of a small word": ("gt mera", "μερα"),
    "short form and english": ("nmz java", "νομιζω java"),
    # the tokens have no final sigma, the answer does
    "final sigma": ("ergasias", "εργασιας"),
    "final sigma of a short word": ("deiktes", "δεικτες"),
    "no sigma at the end": ("statistikh", "στατιστικη"),
}


@cases("question, expected", CASES)
def test_greek_question(lookup, question, expected):
    assert greek_question(question, lookup) == expected


# (question, {word of the files: in how many chunks}, expected)
VOCAB_CASES = {
    "the most common of the words that sound the same": ("mera", {"μερα": 3, "μαιρα": 19}, "μαιρα"),
    "greek stop words are never the answer": ("pou mera", {"πουμ": 1, "μερα": 2}, "μερα"),
    "nothing in the files": ("pws", {}, "pws"),
    # words that are english too (meta, pos, ego) are not small, but their greek form is a stop word: they stay
    "english that sounds greek": ("meta mera", {"μετα": 500, "μερα": 19, "meta": 3}, "meta μερα"),
    "short form that the files do not have": ("nmz", {}, "νομιζω"),
    "sigma at both ends": ("sos", {"σοσ": 3}, "σος"),
    "sigma before a letter": ("sosta", {"σοστα": 3}, "σοστα"),
}


@cases("question, vocab, expected", VOCAB_CASES)
def test_the_words_of_the_files_decide(question, vocab, expected):
    assert convert(question, vocab) == expected


# the latin word stays when the files have it more often than the greek one
@pytest.mark.parametrize("latin,greek,expected", [(50, 19, "mera"), (19, 19, "mera"), (18, 19, "μερα"), (0, 1, "μερα")])
def test_latin_or_greek(latin, greek, expected):
    assert convert("mera", {"mera": latin, "μερα": greek}) == expected


# --- many words: written in greeklish the simple way, back to the same word ---

WORDS = ["βιβλιοθηκη", "πανεπιστημιο", "εργασια", "μαθημα", "εξεταση", "βαθμολογια", "συναρτηση", "μεταβλητη",
         "προγραμμα", "αρχειο", "φακελοσ", "εικονα", "κειμενο", "ημερομηνια", "προθεσμια", "λυση", "ασκηση",
         "παρουσιαση", "αναφορα", "πινακασ", "γραφημα", "δικτυο", "βαση", "δεδομενα", "αλγοριθμοσ"]


def simple_greeklish(word):
    return "".join(GREEK_ONE.get(c, c) for c in word)


@pytest.mark.parametrize("word", WORDS)
def test_round_trip(word):
    vocab = {w: 10 for w in WORDS}
    expected = word[:-1] + "ς" if word.endswith("σ") else word
    assert convert(simple_greeklish(word), vocab) == expected


def test_round_trip_sentence():
    vocab = {w: 10 for w in WORDS}
    question = "pou einai to " + " ".join(simple_greeklish(w) for w in WORDS[:6]) + " tou mathimatos?"
    assert convert(question, vocab) == " ".join(WORDS[:6]) + " mathimatos?"


# --- it does not change anything ---

def test_same_answer_twice(lookup):
    before = dict(lookup.vocabulary)
    first = greek_question("poia mera einai h paradosh", lookup)
    assert greek_question("poia mera einai h paradosh", lookup) == first
    assert lookup.vocabulary == before


def test_returns_a_string(lookup):
    assert type(greek_question("mera", lookup)) is str and type(greek_question("java", lookup)) is str
