# the saved vector index (D143): the vectors of the chunks in one file, so a search does not embed them again
# the rule: what is loaded answers exactly as what was saved; vectors of other chunks, of another model,
# of older code or a damaged file are an error that says what to run, never a wrong answer
import pickle
from pathlib import Path

import numpy as np
import pytest

from helpers.chunks import chunk
from rag_fs.models import UserError
from rag_fs.index import store, vectors
from rag_fs.index.store import SearchIndex, load_labeled, save_labeled
from rag_fs.index.vectors import VectorIndex

JINA = "jinaai/jina-embeddings-v5-text-nano|2048|Document: "
CHUNKS = [chunk("a#0", path="σχολή/πτυχιακή.docx"), chunk("a#1", path="σχολή/πτυχιακή.docx"), chunk("b#0", path="src/retriever.py"),
          chunk("c#0", path="money.txt")]
VECTORS = [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, -3]]
QUESTIONS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0.5, -0.2, 0.1], [0, 0, 0]]


def answers(index):
    return [index.search(np.array(q, dtype=np.float32), n=10) for q in QUESTIONS]


@pytest.fixture
def index():
    return VectorIndex.build(CHUNKS, VECTORS)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "vectors-content_aware.pkl"


def same(one, other):
    assert one.chunk_ids == other.chunk_ids
    assert one.file_paths == other.file_paths
    assert one.matrix.dtype == other.matrix.dtype == np.float32
    assert np.array_equal(one.matrix, other.matrix)


# --- there and back ---

def test_there_and_back(index, path):
    index.save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    assert isinstance(loaded, VectorIndex)
    same(loaded, index)
    assert answers(loaded) == answers(index)
    assert loaded.search(np.array([1, 0, 0]), 1) == [("a#0", 1.0)]


def test_empty_index(path):
    VectorIndex().save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    assert len(loaded) == 0
    assert loaded.search(np.array([1, 0, 0])) == []
    loaded.add(CHUNKS[:1], VECTORS[:1])          # and it can grow like a new one
    assert loaded.search(np.array([1, 0, 0])) == [("a#0", 1.0)]


# the size of the real one: bge-m3 or jina vectors, every number comes back exactly, and as float32
def test_big_index_exactly(path):
    rows = np.random.default_rng(7).normal(size=(3000, 1024)).astype(np.float32)
    big = VectorIndex.build([chunk(f"f{i}#0", path=f"f{i}.txt") for i in range(3000)], rows)
    big.save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    same(loaded, big)
    question = rows[1234] + 0.01
    assert loaded.search(question, 5) == big.search(question, 5)
    assert path.stat().st_size < 1.5 * rows.nbytes       # the numbers as they are, not as text


# the whole reason to save: loading embeds nothing and normalizes nothing again
def test_load_builds_nothing(index, path, monkeypatch):
    index.save(path, "abc", JINA)
    before = answers(index)

    def no(*args, **kwargs):
        raise AssertionError("built again")
    monkeypatch.setattr(VectorIndex, "add", no)
    monkeypatch.setattr(VectorIndex, "build", no)
    loaded = VectorIndex.load(path, "abc", JINA)
    monkeypatch.undo()
    assert answers(loaded) == before


# a loaded index changes like any other, and is saved again
def test_loaded_index_can_change(index, path):
    index.save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    loaded.remove([Path("σχολή")])
    loaded.add([chunk("new#0", path="new.txt")], [[0, 0, 1]])
    loaded.save(path, "def", JINA)
    again = VectorIndex.load(path, "def", JINA)
    fresh = VectorIndex.build([CHUNKS[2], CHUNKS[3], chunk("new#0", path="new.txt")], [VECTORS[2], VECTORS[3], [0, 0, 1]])
    same(again, fresh)


# --- a file that must not be used: an error that says to run embed ---


# another model in the yaml: its vectors mean other things, even with the same size (the signature of vector_cache)
@pytest.mark.parametrize("model", ["BAAI/bge-m3|2048|", "jinaai/jina-embeddings-v5-text-nano|1024|Document: ",
                                   "jinaai/jina-embeddings-v5-text-nano|2048|Document:",
                                   "jinaai/jina-embeddings-v5-text-nano|2048|", "", "JINAAI/jina-embeddings-v5-text-nano|2048|Document: "])
def test_other_model(index, path, model):
    index.save(path, "abc", JINA)
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", model)


def label(source="abc", model=JINA):
    return {"version": vectors.VERSION, "source": source, "model": model}


# --- the label is read first: a wrong label does not read the big part at all ---

READ = []


def read_the_big_part():
    READ.append(1)
    return None


class Big:
    def __reduce__(self):
        return (read_the_big_part, ())


@pytest.mark.parametrize("source,model,read", [("abc", JINA, 1), ("abd", JINA, 0), ("abc", "BAAI/bge-m3|2048|", 0)])
def test_label_first(path, source, model, read):
    READ.clear()
    path.write_bytes(pickle.dumps(label()) + pickle.dumps(Big()))
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, source, model)
    assert len(READ) == read


# --- the two helpers that both indexes use ---

def test_helpers_there_and_back(tmp_path):
    path = tmp_path / "x" / "thing.pkl"
    save_labeled(path, {"kind": "test", "n": 1}, {"ένα": [1, 2]})
    assert load_labeled(path, {"kind": "test", "n": 1}, dict, "make") == {"ένα": [1, 2]}


@pytest.mark.parametrize("wrong", [{"kind": "test", "n": 2}, {"kind": "test"}, {"kind": "test", "n": 1, "more": 0}, {}])
def test_helpers_need_the_same_label(tmp_path, wrong):
    path = tmp_path / "thing.pkl"
    save_labeled(path, {"kind": "test", "n": 1}, {"a": 1})
    with pytest.raises(ValueError, match="run make"):
        load_labeled(path, wrong, dict, "make")


def test_helpers_need_the_kind(tmp_path):
    path = tmp_path / "thing.pkl"
    save_labeled(path, {"n": 1}, [1, 2])
    with pytest.raises(ValueError, match="run make"):
        load_labeled(path, {"n": 1}, dict, "make")


def test_helpers_say_what_to_run(tmp_path):
    with pytest.raises(UserError, match="run make"):
        load_labeled(tmp_path / "none.pkl", {"n": 1}, dict, "make")


# the BM25 file keeps its shape (label, then the index): the index of the real corpus need not be made again
def test_bm25_file_is_as_before(path):
    bm25 = SearchIndex.build(CHUNKS)
    path.write_bytes(pickle.dumps({"version": store.VERSION, "source": "abc"}) + pickle.dumps(bm25))
    loaded = SearchIndex.load(path, "abc")
    assert loaded.search("text") == bm25.search("text") != []
    bm25.save(path, "abc")
    with path.open("rb") as f:
        assert pickle.load(f) == {"version": store.VERSION, "source": "abc"}
        assert isinstance(pickle.load(f), SearchIndex)
