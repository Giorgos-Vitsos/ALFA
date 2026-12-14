# the tokenizer of BM25: the same for chunks and questions
# each word gives its whole form and its parts, so "playerMovement", "player_movement" and "player movement" meet
import pytest

from helpers.cases import cases
from rag_fs.index.tokenizer import STOP_WORDS, TokenizerOptions, normalize, tokenize

ALL = TokenizerOptions(stop_words=False)

# normalize: no accents, lower case, one sigma
NORMALIZE_CASES = {
    "accent": ("Πτυχιακή", "πτυχιακη"),
    "capitals": ("ΠΡΟΣΟΧΉΣ", "προσοχησ"),
    "final sigma": ("προσοχής", "προσοχησ"),
    "dialytika": ("Ϊ ΐ ϋ ΰ", "ι ι υ υ"),
    "latin": ("Café Ñandú", "cafe nandu"),
    # NFKD and not NFD: text from pdf has ligatures and superscripts
    "ligatures and superscripts": ("ﬁle ﬂow m²", "file flow m2"),
}

# every word, the small ones too
ALL_CASES = {
    # the repeats stay: BM25 counts how many times a word is in a chunk
    "repeats": ("data, Data; DATA.", ["data", "data", "data"]),
    "kinds of space": ("alpha\tbeta\ngamma\r\ndelta", ["alpha", "beta", "gamma", "delta"]),
    "greek sentence": ("Η Πτυχιακή μου είναι έτοιμη.", ["η", "πτυχιακη", "μου", "ειναι", "ετοιμη"]),
    # the Greek question mark is ";" and the Greek colon is "·"
    "greek punctuation": ("ναι· όχι;", ["ναι", "οχι"]),
    "final sigma everywhere": ("ΣΑΣ σας Σας", ["σασ", "σασ", "σασ"]),
    "numbers": ("2024 0031 7", ["2024", "0031", "7"]),
    "stop words": ("the a of", ["the", "a", "of"]),
    "greek camel case": ("ΤοΚείμενο", ["τοκειμενο", "το", "κειμενο"]),
    "hyphen": ("e-mail", ["e-mail", "email", "e", "mail"]),
    # a hyphen joins only between two word characters
    "hyphen not between words": ("--force -x y- x--y", ["force", "x", "y", "x", "y"]),
    # the dot at the end of the sentence is not part of the name
    "file name at the end of a sentence": ("Δες το main.py.", ["δεσ", "το", "main.py", "main", "py"]),
    "file name with a hyphen": ("my-notes.md", ["my-notes.md", "my-notes", "mynotes", "my", "notes", "md"]),
}

# as a chunk or a question is read: without the stop words
CASES = {
    # --- nothing ---
    "empty": ("", []),
    "blank": ("   \n\t ", []),
    "only punctuation": ("!!! ... ;;; --- ()[]{} « » · ;", []),
    # a run of underscores (lines of a form) has no letter or digit, so it is no word
    "lines of a form": ("Όνομα: ________ ____", ["ονομα"]),
    # --- stop words ---
    "stop words": ("the a of", []),
    "greek stop words": ("Τι δήλωσα στην πτυχιακή;", ["δηλωσα", "πτυχιακη"]),
    "english stop words": ("What is the size of my file", ["is", "size", "file"]),
    # words that are also code keywords never go: "for x in range" must still be found
    "code keywords stay": ("for x in range if not and or with this do where is",
                           ["for", "x", "in", "range", "if", "not", "and", "or", "with", "this", "do", "where", "is"]),
    # the name stays, the small part goes
    "stop word inside a name": ("the_end", ["the_end", "theend", "end"]),
    # --- names: the whole form, then the parts ---
    "camel case": ("playerMovement", ["playermovement", "player", "movement"]),
    "snake case": ("player_movement", ["player_movement", "playermovement", "player", "movement"]),
    "capitals, then a word": ("HTTPServer", ["httpserver", "http", "server"]),
    "capitals inside a name": ("parseXMLFile", ["parsexmlfile", "parse", "xml", "file"]),
    "all capitals is one word": ("README ΠΤΥΧΙΑΚΗ", ["readme", "πτυχιακη"]),
    "id with hyphens": ("INV-2024-0031", ["inv-2024-0031", "inv20240031", "inv", "2024", "0031"]),
    "hyphen and digits": ("covid-19", ["covid-19", "covid19", "covid", "19"]),
    "underscores around": ("__init__", ["__init__", "init"]),
    # --- letters and digits ---
    "course code": ("cs345", ["cs345", "cs", "345"]),
    "greek course code": ("ΗΥ345", ["ηυ345", "ηυ", "345"]),
    "one switch splits": ("utf8 2nd", ["utf8", "utf", "8", "2nd", "2", "nd"]),
    # a hash or a long id switches many times: it stays whole, or it would give many junk tokens
    "many switches stay whole": ("87103a2c a1b2", ["87103a2c", "a1b2"]),
    "camel part with digits": ("parseXml2", ["parsexml2", "parse", "xml2", "xml", "2"]),
    # --- files, paths, dates ---
    "file name": ("budget_2024.xlsx", ["budget_2024.xlsx", "budget_2024", "budget2024", "budget", "2024", "xlsx"]),
    "file name in brackets": ("(main.py),", ["main.py", "main", "py"]),
    "file name with underscores": ("__init__.py", ["__init__.py", "__init__", "init", "py"]),
    "two extensions": ("data.tar.gz", ["data.tar.gz", "data.tar", "data", "tar", "gz"]),
    "greek file name": ("Εργασία_Τελική.docx", ["εργασια_τελικη.docx", "εργασια_τελικη", "εργασιατελικη", "εργασια",
                                                "τελικη", "docx"]),
    "unix path": ("src/rag_fs/cli.py", ["src/rag_fs/cli.py", "src/rag_fs/cli", "src", "rag_fs", "ragfs", "rag", "fs",
                                        "cli", "py"]),
    "windows path": (r"C:\Docs\Work\notes.txt", [r"c:\docs\work\notes.txt", r"c:\docs\work\notes", "c", "docs", "work",
                                                 "notes", "txt"]),
    # "://" and ":\" are two joiners in a row, but they keep a link or a drive in one name
    "link": ("https://example.com/docs/index.html", ["https://example.com/docs/index.html",
                                                     "https://example.com/docs/index", "https", "example", "com", "docs",
                                                     "index", "html"]),
    "date and time": ("28/11/2026 10:30", ["28/11/2026", "28", "11", "2026", "10:30", "10", "30"]),
    "decimal": ("3.14", ["3.14", "3", "14"]),
    "email address": ("user@example.com", ["user@example.com", "user@example", "user", "example", "com"]),
}


@cases("text, expected", NORMALIZE_CASES)
def test_normalize(text, expected):
    assert normalize(text) == expected


@cases("text, expected", ALL_CASES)
def test_tokenize_every_word(text, expected):
    assert tokenize(text, ALL) == expected


@cases("text, expected", CASES)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


# the list is compared with normalized tokens, so it must be written like them (no accents, no ς)
def test_stop_list_is_normalized():
    assert STOP_WORDS
    for w in STOP_WORDS:
        assert normalize(w) == w, w


# --- the same for chunks and questions ---

# a word from a name and the same word typed alone give the same token
def test_question_meets_the_name():
    chunk = set(tokenize("def updatePlayerMovement(self):"))
    question = tokenize("player movement")
    assert question == ["player", "movement"]
    assert set(question) <= chunk


def test_accents_do_not_matter():
    assert tokenize("ΠΤΥΧΙΑΚΗ") == tokenize("πτυχιακή") == tokenize("Πτυχιακη")


# --- the options ---

def test_stop_words_go_by_default():
    assert TokenizerOptions().stop_words is True


def test_options_are_frozen():
    with pytest.raises(AttributeError):
        TokenizerOptions().stop_words = False  # type: ignore[misc]
