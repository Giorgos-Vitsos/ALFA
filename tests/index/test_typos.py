# typos in questions (D131): an unknown word finds the near words of the index, in the same group (D130)
# the search is SymSpell: every word of the index with up to k letters deleted, so a question needs only lookups
import random
import statistics
import time

import pytest

from helpers.cases import cases
from rag_fs.index.greeklish import GreeklishLookup, expand_query
from rag_fs.index.tokenizer import STOP_WORDS
from rag_fs.index.typos import PREFIX, TypoIndex, deletions, max_distance, osa_distance


# --- how far a typo may be: like fuzziness AUTO of Elasticsearch ---

@pytest.mark.parametrize("word,k", [("", 0), ("a", 0), ("ab", 0), ("abc", 1), ("abcde", 1), ("abcdef", 2),
                                    ("πτυχιακη", 2), ("internationalization", 2)])
def test_max_distance(word, k):
    assert max_distance(word) == k


# --- the distance: insert, delete, change, or swap two letters next to each other, each costs 1 ---

@pytest.mark.parametrize("a,b,d", [
    ("model", "model", 0),
    ("model", "modal", 1),          # change
    ("model", "models", 1),         # insert
    ("model", "mode", 1),           # delete
    ("retreiver", "retriever", 1),  # swap: the most common typing mistake
    ("πτυχιακι", "πτυχιακη", 1),
    ("ab", "ba", 1),
    ("model", "nodal", 2),
    ("", "abc", 3),
    ("", "", 0),
])
def test_osa_distance(a, b, d):
    assert osa_distance(a, b, 5) == d
    assert osa_distance(b, a, 5) == d


# over the limit it stops early and gives limit + 1, whatever the real distance is
def test_osa_distance_limit():
    assert osa_distance("abcdefgh", "zyxwvuts", 2) == 3
    assert osa_distance("a", "abcdefgh", 2) == 3
    assert osa_distance("model", "nodal", 1) == 2
    assert osa_distance("model", "nodal", 2) == 2
    assert osa_distance("aa", "bbbb", 2) == 3        # the last row is near, but the end is 4 away
    assert osa_distance("aa", "bbbb", 5) == 4


# a swap is one edit only when the two letters are next to each other
def test_osa_distance_swap_far_apart():
    assert osa_distance("abcd", "dbca", 5) == 2


# --- the deletions that SymSpell stores ---

def test_deletions():
    assert deletions("abc", 0) == {"abc"}
    assert deletions("abc", 1) == {"abc", "bc", "ac", "ab"}
    assert deletions("abc", 2) == {"abc", "bc", "ac", "ab", "a", "b", "c"}
    assert deletions("aab", 1) == {"aab", "ab", "aa"}
    assert deletions("", 2) == {""}


def test_prefix():
    assert PREFIX == 7


# --- the index ---


LONG = {"internationalization": 3}
# (word of the question, {word of the index: in how many chunks}, the words near it)
NEAR_CASES = {
    "greek": ("πτυχιακι", {"πτυχιακη": 40}, ["πτυχιακη"]),
    "two letters swapped": ("retreiver", {"retriever": 3}, ["retriever"]),
    # a word of the index is never changed, even if another word is near it
    "a known word stays": ("data", {"data": 5, "date": 9}, []),
    "two letters are never corrected": ("ac", {"ab": 3}, []),
    "a short word, one edit": ("mdoel", {"model": 5}, ["model"]),
    "a short word, two edits is another word": ("mxdxl", {"model": 5}, []),
    "a long word, two letters missing": ("retrivr", {"retriever": 3}, ["retriever"]),
    "a long word, three letters missing": ("rtrivr", {"retriever": 3}, []),
    "a tie goes by the word": ("mox", {"mob": 5, "mod": 5, "moa": 5}, ["moa", "mob", "mod"]),
    # an id with a digit or a name with a dot is no typo: inv-2024-0032 is another invoice, not a mistake
    "course code": ("cs346", {"cs345": 5}, []),
    "file name": ("main.pi", {"main.py": 3}, []),
    "name with an underscore": ("my_mian", {"cs345": 5, "main.py": 3, "inv": 2}, []),
    "one edit from a word, but it has a digit": ("model2", {"model": 5}, []),
    "one edit from a word, but it has an underscore": ("mo_del", {"model": 5}, []),
    "and they are never the answer either": ("modelz", {"model2": 5, "models": 3, "model_s": 9}, ["models"]),
    # a stop word is never the answer: it would add nothing to the search
    "greek stop word": ("τηξ", {"την": 500, "the": 900}, []),
    "english stop word": ("thx", {"the": 900}, []),
    # the prefix only makes the index smaller: a typo after letter 7 is still found
    "another letter after the prefix": ("internationalisation", LONG, ["internationalization"]),
    "a swap inside the prefix": ("intrenationalization", LONG, ["internationalization"]),
    "a swap after the prefix": ("internationalizatoin", LONG, ["internationalization"]),
    "the end is missing": ("internationalizati", LONG, ["internationalization"]),
    "empty index": ("model", {}, []),
}


@cases("word, vocab, expected", NEAR_CASES)
def test_near(word, vocab, expected):
    assert TypoIndex(vocab).near(word) == expected


# nearest first, then the most common, then by the word, so the order never changes
def test_ranking():
    index = TypoIndex({"color": 10, "colours": 50, "coleur": 99, "calnur": 1000, "colour2": 5})
    assert index.near("colour") == ["coleur", "colours", "color"]
    assert index.near("colour", limit=4) == ["coleur", "colours", "color", "calnur"]
    assert index.near("colour", limit=None) == ["coleur", "colours", "color", "calnur"]
    assert index.near("colour", limit=1) == ["coleur"]


# words that are in fewer chunks than min_df are left out (smaller and faster, chosen on dev)
def test_min_df():
    vocab = {"thesis": 1, "basis": 9}
    assert TypoIndex(vocab).near("thesys") == ["thesis"]
    assert TypoIndex(vocab, min_df=2).near("thesys") == []


def test_own_distance():
    index = TypoIndex({"abcdefg": 1, "abc": 1}, distance=lambda w: 1)
    assert index.near("abcdefx") == ["abcdefg"]
    assert index.near("abcdxfx") == []
    assert index.near("abx") == ["abc"]


# the same answers as comparing with every word (the slow, sure way), on random words that are near each other
def test_same_as_comparing_every_word():
    rng = random.Random(7)
    vocab = {"".join(rng.choice("abcde") for _ in range(rng.randint(1, 10))): rng.randint(1, 9) for _ in range(3000)}
    index = TypoIndex(vocab)
    for _ in range(300):
        q = "".join(rng.choice("abcdef") for _ in range(rng.randint(1, 11)))
        if q in vocab:
            continue
        k = max_distance(q)
        expected = sorted((osa_distance(q, w, k), -n, w) for w, n in vocab.items()
                          if k and w not in STOP_WORDS and osa_distance(q, w, k) <= k)
        assert index.near(q, limit=None) == [w for _, _, w in expected], q


# fast: a question must not compare with every word (measured 30/11 on the corpus: about 2 ms a word)
def test_speed():
    rng = random.Random(3)
    letters = "αβγδεζηθικλμνξοπρστυφχψω"
    vocab = {"".join(rng.choice(letters) for _ in range(rng.randint(4, 14))): rng.randint(1, 50) for _ in range(50_000)}
    index = TypoIndex(vocab)
    words = list(vocab)
    times = []
    for _ in range(200):
        w = rng.choice(words)
        q = w[:2] + rng.choice(letters) + w[3:]
        start = time.perf_counter()
        index.near(q)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) < 0.02


# --- greeklish spellings near a key (D129 point 5): "kateftian" leaves out the θ ---


@cases("word, vocab, expected", {
    "a letter is missing": ("kateftian", {"κατευθειαν": 7, "κατευθεια": 50}, ["κατευθειαν"]),
    # a near key is tried only when nothing has the same key
    "the same key wins": ("ypologisths", {"υπολογιστησ": 3, "υπολογιστη": 90}, ["υπολογιστησ"]),
    # short keys have too many neighbours: no near keys under 6 letters
    "short key": ("wrx", {"ωρα": 5}, []),
})
def test_greeklish_near_key(word, vocab, expected):
    assert GreeklishLookup(vocab).to_greek(word) == expected


def test_greeklish_near_can_be_off():
    assert GreeklishLookup({"κατευθειαν": 7}, near=False).to_greek("kateftian") == []


# --- in the question: typos go in the group of the word, so they count as one word (D130) ---

VOCAB = {"πτυχιακη": 40, "retriever": 3, "δουλευει": 4, "bm25": 9, "ptyxiak": 1, "readme": 50}


@pytest.fixture
def lookup():
    return GreeklishLookup(VOCAB)


@pytest.fixture
def typos():
    return TypoIndex(VOCAB)


@cases("words, expected", {
    "greek typo": (["πτυχιακι"], [["πτυχιακι", "πτυχιακη"]]),
    "english typo": (["retreiver"], [["retreiver", "retriever"]]),
    "known word": (["πτυχιακη"], [["πτυχιακη"]]),
    # greeklish found the word, so no typos are added on top of it
    "greeklish before typos": (["ptyxiakh"], [["ptyxiakh", "πτυχιακη"]]),
    "numbers are not corrected": (["bm26"], [["bm26"]]),
    "small words still go": (["ti", "gia", "readme"], [["readme"]]),
})
def test_expand_with_typos(lookup, typos, words, expected):
    assert expand_query(words, lookup, typos) == expected


def test_expand_without_typos(lookup):
    assert expand_query(["πτυχιακι", "retreiver"], lookup) == [["πτυχιακι"], ["retreiver"]]
