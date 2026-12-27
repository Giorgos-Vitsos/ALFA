# the saved search index: BM25, greeklish and typos in one file, so a search does not build them again
# the rule: what is loaded answers exactly as what was saved, and an old or damaged file is an error, never a wrong answer
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers.chunks import chunk
from rag_fs.index import keyword
from rag_fs.index.greeklish import GreeklishLookup, expand_query
from rag_fs.index.keyword import KeywordIndex
from rag_fs.index.store import SearchIndex
from rag_fs.index.tokenizer import TokenizerOptions, tokenize
from rag_fs.index.typos import TypoIndex

CHUNKS = [chunk("thesis", "Η πτυχιακή μου δουλεύει", "σχολή/πτυχιακή.docx"),
          chunk("retr", "the retriever finds chunks, retriever", "src/retriever.py"),
          chunk("other", "άλλο κείμενο για budget_2024.xlsx", "money.txt"),
          chunk("empty", "!!!", "x.txt")]

# a word as it is, greeklish, typos in Greek and in Latin, a file name, many words, an unknown word, nothing
QUESTIONS = ["retriever", "ptyxiakh", "πτυχιακι", "retreiver", "budget_2024.xlsx", "douleyei to keimeno", "zzzzzz", ""]


def ask(index, question):
    groups = expand_query(tokenize(question, index.keyword.options), index.lookup, index.typos)
    return index.keyword.search(groups, n=100)


def answers(index):
    return {q: ask(index, q) for q in QUESTIONS}


@pytest.fixture
def index():
    return SearchIndex.build(CHUNKS)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "index.pkl"


# --- build: the three parts, made from the same chunks ---

def test_build(index):
    assert isinstance(index.keyword, KeywordIndex)
    assert isinstance(index.lookup, GreeklishLookup)
    assert isinstance(index.typos, TypoIndex)
    assert len(index.keyword) == 4


@pytest.mark.parametrize("question,first", [("retriever", "retr"), ("ptyxiakh", "thesis"), ("πτυχιακι", "thesis"),
                                            ("retreiver", "retr"), ("budget_2024.xlsx", "other")])
def test_build_answers(index, question, first):
    assert ask(index, question)[0][0] == first


# these sound like μας, των, το and σαν, and the search used to throw them away
@pytest.mark.parametrize("question, right", [("mass", "mass"), ("electron mass", "mass"), ("the mass of it", "mass"), ("Τι είναι mass;", "mass"),
                                             ("town", "town"), ("two", "two"), ("san francisco", "san")])
def test_common_english_words_are_searched(question, right):
    texts = {"mass": "the mass of a thing", "town": "a small town", "two": "two dogs", "san": "a trip to san francisco"}
    found = SearchIndex.build([chunk(name, text, f"{name}.txt") for name, text in texts.items()]).search(question)
    assert [name for name, _ in found] == [right]


def test_small_words_of_a_greeklish_question_are_not_searched():
    index = SearchIndex.build([*CHUNKS, chunk("trip", "san francisco, mass", "trip.txt")])
    assert [name for name, _ in index.search("san ptyxiakh mou pou einai h mass")] == ["thesis"]


# greeklish and typos need in how many chunks each word is (df), not its column: the most common word comes first
def test_build_uses_the_frequencies():
    index = SearchIndex.build([chunk("1", "model πωλη"), chunk("2", "model πωλη"), chunk("3", "modem πολη")])
    assert index.typos.near("modeo") == ["model", "modem"]
    assert index.lookup.to_greek("poli") == ["πωλη", "πολη"]


def test_build_options():
    options = TokenizerOptions(stop_words=False)
    index = SearchIndex.build(CHUNKS, options=options)
    assert index.keyword.options == options
    assert [h[0] for h in index.keyword.search([["the"]])] == ["retr"]


def test_build_in_parallel():
    assert answers(SearchIndex.build(CHUNKS, workers=2)) == answers(SearchIndex.build(CHUNKS))


def test_build_same_ids():
    with pytest.raises(ValueError):
        SearchIndex.build([CHUNKS[0], CHUNKS[0]])


# --- save and load ---

def test_there_and_back(index, path):
    index.save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    assert isinstance(loaded, SearchIndex)
    assert answers(loaded) == answers(index)
    assert ask(loaded, "ptyxiakh") != []
    assert loaded.keyword.document_frequencies() == index.keyword.document_frequencies()
    assert loaded.keyword.file_paths == index.keyword.file_paths


def test_settings_are_saved(path):
    index = SearchIndex.build(CHUNKS, options=TokenizerOptions(stop_words=False))
    index.keyword.k1, index.keyword.b = 2.0, 0.5
    index.save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    assert (loaded.keyword.options, loaded.keyword.k1, loaded.keyword.b) == (TokenizerOptions(stop_words=False), 2.0, 0.5)
    assert answers(loaded) == answers(index)


def test_empty_index(path):
    SearchIndex.build([]).save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    assert len(loaded.keyword) == 0
    assert ask(loaded, "retriever") == []


# the whole reason to save: loading builds nothing again
def test_load_builds_nothing(index, path, monkeypatch):
    index.save(path, "abc")
    before = answers(index)

    def no(*args, **kwargs):
        raise AssertionError("built again")
    monkeypatch.setattr(TypoIndex, "__init__", no)
    monkeypatch.setattr(GreeklishLookup, "__init__", no)
    monkeypatch.setattr(KeywordIndex, "__init__", no)
    monkeypatch.setattr(keyword, "tokenize_all", no)
    assert answers(SearchIndex.load(path, "abc")) == before


# saved by one process, loaded by another (Python gives other hash() numbers to each process)
@pytest.mark.parametrize("seed", ["1", "2"])
def test_other_process(index, path, seed):
    index.save(path, "abc")
    code = ("import sys; from pathlib import Path; from rag_fs.index.store import SearchIndex; "
            "i = SearchIndex.load(Path(sys.argv[1]), 'abc'); "
            "print(i.typos.near('retreiver') == ['retriever'], i.lookup.to_greek('ptyxiakh') == ['πτυχιακη'], "
            "i.keyword.search([['retriever']])[0][0])")
    env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, env=env)
    assert out.stdout.split() == ["True", "True", "retr"], out.stderr


# a loaded index can change like any other, and be saved again
def test_loaded_index_can_change(index, path):
    index.save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    loaded.keyword.remove([Path("money.txt")])
    loaded.keyword.add([chunk("new", "kiwi retriever", "new.txt")])
    loaded.save(path, "def")
    again = SearchIndex.load(path, "def")
    fresh = KeywordIndex.build([CHUNKS[0], CHUNKS[1], CHUNKS[3], chunk("new", "kiwi retriever", "new.txt")])
    for groups in [[["kiwi"]], [["retriever"]], [["budget"]], [["πτυχιακη"], ["kiwi"]]]:
        assert again.keyword.search(groups) == fresh.search(groups)
