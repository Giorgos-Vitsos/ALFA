# both indexes are saved the same way: a label, then the index (D134, D143)
# every test here runs for the BM25 index and for the vectors; what is only for one of them is in test_store and test_vector_store
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from helpers.chunks import chunk
from rag_fs.models import UserError
from rag_fs.index import store, vectors
from rag_fs.index.store import SearchIndex
from rag_fs.index.vectors import VectorIndex

MODEL = "fake/model|2048|d: "
CHUNKS = [chunk("thesis", "Η πτυχιακή μου δουλεύει", "σχολή/πτυχιακή.docx"),
          chunk("retr", "the retriever finds chunks, retriever", "src/retriever.py"),
          chunk("other", "άλλο κείμενο για budget_2024.xlsx", "money.txt")]
VECTORS = [[1, 0, 0], [0.9, 0.1, 0], [0, 0, -3]]


def bm25_answers(index):
    return [index.search(q) for q in ("retriever", "ptyxiakh", "budget_2024.xlsx", "zzzzzz")]


def vector_answers(index):
    return [index.search(np.array(q, dtype=np.float32), 10) for q in ([1, 0, 0], [0, 0, 1], [0.5, -0.2, 0.1])]


BM25 = SimpleNamespace(
    command="run index", module=store, kind=SearchIndex, part="keyword", more=(), answers=bm25_answers,
    label={"version": store.VERSION, "source": "abc"},
    build=lambda: SearchIndex.build(CHUNKS), other=lambda: SearchIndex.build([chunk("old", "kiwi")]))
DENSE = SimpleNamespace(
    command="run embed", module=vectors, kind=VectorIndex, part=None, more=(MODEL,), answers=vector_answers,
    label={"version": vectors.VERSION, "source": "abc", "model": MODEL},
    build=lambda: VectorIndex.build(CHUNKS, VECTORS), other=lambda: VectorIndex.build([chunk("old")], [[1, 1, 1]]))


# the tests that run for both: what differs is in BM25 and DENSE above
@pytest.fixture(params=[BM25, DENSE], ids=["bm25", "vectors"])
def saved(request):
    return request.param


@pytest.fixture
def path(tmp_path):
    return tmp_path / "index.pkl"


def save(saved, path, source="abc", index=None):
    (index or saved.build()).save(path, source, *saved.more)


def load(saved, path, source="abc"):
    return saved.kind.load(path, source, *saved.more)


# the file gives the same answers as an index that was never saved
def works(saved, path, source="abc"):
    expected = saved.answers(saved.build())
    assert any(expected)
    assert saved.answers(load(saved, path, source)) == expected


# it stops, and says which command to run
def refused(saved, path, source="abc"):
    with pytest.raises(ValueError, match=saved.command):
        load(saved, path, source)


# --- where it is saved ---

@pytest.mark.parametrize("place", ["data/index/i.pkl", "τα αρχεία μου/ευρετήριο 1.pkl"], ids=["new folders", "Greek with spaces"])
def test_makes_the_folders(saved, tmp_path, place):
    save(saved, tmp_path / place)
    works(saved, tmp_path / place)


def test_save_changes_nothing(saved, path):
    index = saved.build()
    before = saved.answers(index)
    save(saved, path, index=index)
    assert saved.answers(index) == before


def test_save_again_replaces(saved, path):
    save(saved, path, "one", saved.other())
    save(saved, path, "two")
    works(saved, path, "two")
    refused(saved, path, "one")


def test_leaves_one_file(saved, path):
    save(saved, path)
    save(saved, path)
    assert list(path.parent.iterdir()) == [path]


# a save that stops half way leaves the old file as it was (a lambda cannot be saved, so the save fails)
def test_failed_save_keeps_the_old_file(saved, path):
    save(saved, path)
    before = path.read_bytes()
    broken = saved.build()
    setattr(getattr(broken, saved.part) if saved.part else broken, "extra", lambda: 0)
    with pytest.raises(Exception):
        save(saved, path, "def", broken)
    assert path.read_bytes() == before
    works(saved, path)
    save(saved, path, "def")                     # and the next save works
    works(saved, path, "def")


# --- a file that must not be used: an error that says what to do ---

def test_no_file(saved, path):
    with pytest.raises(UserError, match=saved.command):
        load(saved, path)


def test_folder_in_its_place(saved, tmp_path):
    with pytest.raises(UserError, match=saved.command):
        load(saved, tmp_path)


# the chunks changed since it was saved: source is the sha256 of the chunks file
@pytest.mark.parametrize("source", ["abd", "", "ABC", "abc "])
def test_other_chunks(saved, path, source):
    save(saved, path)
    refused(saved, path, source)


# the code of the index changed since it was saved
def test_other_version(saved, path, monkeypatch):
    monkeypatch.setattr(saved.module, "VERSION", saved.module.VERSION + 1)
    save(saved, path)
    monkeypatch.undo()
    refused(saved, path)


@pytest.mark.parametrize("content", [b"", b"hello", b"\x00" * 100, b"\x80\x05", b'{"version": 1}', "ευρετήριο".encode(),
                                     pickle.dumps(None), pickle.dumps([1, 2]), pickle.dumps({"a": 1}),
                                     np.zeros((4, 3), dtype=np.float32).tobytes()])
def test_not_an_index(saved, path, content):
    path.write_bytes(content)
    refused(saved, path)


@pytest.mark.parametrize("part", [0.1, 0.5, 0.9, 0.999, "all but one byte"])
def test_cut_file(saved, path, part):
    save(saved, path)
    data = path.read_bytes()
    path.write_bytes(data[:-1] if isinstance(part, str) else data[:int(len(data) * part)])
    refused(saved, path)


# the right label, but something else where the index should be
@pytest.mark.parametrize("other", [None, [1, 2], "index", {"keyword": 1}, {"matrix": 1}, np.zeros((4, 3), dtype=np.float32)],
                         ids=["none", "list", "text", "keyword", "matrix", "numbers"])
def test_something_else_inside(saved, path, other):
    path.write_bytes(pickle.dumps(saved.label) + pickle.dumps(other))
    refused(saved, path)


# saved by older code: it needs a file or a class that the code does not have any more
@pytest.mark.parametrize("gone", [b"crag_fs.index.no_such_file\nThing\n.", b"crag_fs.index.store\nNoSuchClass\n.",
                                  b"crag_fs.index.vectors\nNoSuchClass\n."])
def test_saved_by_older_code(saved, path, gone):
    path.write_bytes(pickle.dumps(saved.label) + gone)
    refused(saved, path)


# --- one is not the other, even with the same chunks ---

def test_one_is_not_the_other(path):
    save(BM25, path)
    refused(DENSE, path)
    save(DENSE, path)
    refused(BM25, path)


def test_bm25_inside_with_the_label_of_the_vectors(path):
    path.write_bytes(pickle.dumps(DENSE.label) + pickle.dumps(BM25.build()))
    refused(DENSE, path)


def test_side_by_side(tmp_path):
    save(BM25, tmp_path / "index-content_aware.pkl")
    save(DENSE, tmp_path / "vectors-content_aware.pkl")
    works(BM25, tmp_path / "index-content_aware.pkl")
    works(DENSE, tmp_path / "vectors-content_aware.pkl")


# a change in the BM25 code does not throw away 46 minutes of embeddings, and the other way round
@pytest.mark.parametrize("changed,other", [(BM25, DENSE), (DENSE, BM25)], ids=["bm25 changed", "vectors changed"])
def test_versions_are_apart(path, monkeypatch, changed, other):
    monkeypatch.setattr(changed.module, "VERSION", changed.module.VERSION + 1)
    save(other, path)
    monkeypatch.undo()
    works(other, path)
