# reading a whole corpus with many processes gives the same as with one (D74, D95)
import hashlib
import logging
import os
import time
from pathlib import Path

import pytest

from helpers.files import CODE, NOTES, write, zip_bytes
from helpers.parsing import read_all
from rag_fs.config import CorpusConfig
from rag_fs import utils
from rag_fs.ingest import pipeline
from rag_fs.ingest.cache import get_cached, open_cache
from rag_fs.ingest.file_scanner import ScannedFile, scan
from rag_fs.ingest.parsers import OCR_PARSERS, PARSERS
from rag_fs.ingest.parsers.text import read_text
from rag_fs.ingest.pipeline import read_files

MIXED = {
    "notes.txt": NOTES, "a/b.md": "# Title\n\nText.", "main.py": CODE, "scan.pdf": b"%PDF-1.4 fake",
    "copy/notes.txt": NOTES, "work.zip": zip_bytes({"in/inside.txt": "Μέσα.", "in/main.py": CODE}),
    "broken.zip": "not a zip", "empty.txt": "", "image.class": b"\xca\xfe\xba\xbe",
}
# archives in archives, copies inside and outside, a broken one
ARCHIVES = {
    "notes.txt": NOTES,
    "work.zip": zip_bytes({"a/notes.txt": NOTES, "a/other.md": "# Other", "a/main.py": CODE, "a/twice.txt": "Δύο φορές.",
                           "b/twice.txt": "Δύο φορές.", "inner.zip": zip_bytes({"deep.txt": "Βαθιά.", "deep.md": "# Deep"})}),
    "copy.zip": zip_bytes({"x.txt": "Από αντίγραφο."}), "broken.zip": "not a zip",
}
both = pytest.mark.parametrize("files", [MIXED, ARCHIVES], ids=["files", "archives"])


# writes the files in a corpus and gives a function that reads it: read(workers=2)
@pytest.fixture
def corpus(tmp_path):
    def make(files):
        root = tmp_path / "corpus"
        write(root, files)
        return lambda **settings: read_all(CorpusConfig(roots=[root]), **settings)
    return make


def texts(docs):
    return [(str(d.file_path), d.raw_text) for d in docs]


def statuses(docs):
    return [(str(d.file_path), d.parse_status) for d in docs]


# the workers start with "forkserver": a clean process, safe when this one runs threads (numpy does)
def test_workers_start_with_forkserver():
    assert utils.START_METHOD == "forkserver"


# --- the same documents ---

# with workers (started the normal way, with the real readers) the documents are the same, in the same order
@pytest.mark.filterwarnings("error::DeprecationWarning")
@both
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("with_cache", [False, True], ids=["no cache", "cache"])
def test_workers_give_the_same_documents(tmp_path, corpus, files, workers, with_cache):
    read = corpus(files)
    db = open_cache(tmp_path / "data" / "cache.db") if with_cache else None
    assert read(db=db, workers=workers) == read()


# the same with the test readers, which also give an OCR document
def test_workers_give_the_same_documents_with_ocr(corpus, logged):
    read = corpus(MIXED)
    plain = read()
    assert ("scan.pdf", "ocr") in statuses(plain)
    assert read(workers=2) == plain


# a copy in another root of the corpus keeps its own root, path and date
def test_workers_copy_in_another_root(tmp_path, logged):
    first, second = tmp_path / "first", tmp_path / "second"
    write(first, {"notes.txt": NOTES})
    write(second, {"b/copy.txt": NOTES})
    os.utime(second / "b" / "copy.txt", (1_000_000, 1_000_000))
    docs = read_all(CorpusConfig(roots=[first, second]), workers=2)
    assert [(str(d.file_path), d.root_id, d.last_modified) for d in docs] == [
        ("notes.txt", "root_0", (first / "notes.txt").stat().st_mtime), ("b/copy.txt", "root_1", 1_000_000)]
    assert logged() == ["notes.txt"]


# a file that fails in a worker is failed, and the run goes on
def test_workers_failed_file(corpus, fork, monkeypatch):
    def broken(path):
        if path.name == "a.txt":
            raise ValueError("broken")
        return read_text(path)
    monkeypatch.setitem(PARSERS, ".txt", broken)
    assert statuses(corpus({"a.txt": NOTES, "b.txt": "Β."})(workers=2)) == [("a.txt", "failed"), ("b.txt", "ok")]


# --- nothing is read twice ---

# with the cache the second run reads nothing
@both
def test_workers_use_the_cache(corpus, db, logged, files):
    read = corpus(files)
    first = read(db=db, workers=2)
    read_once = logged()
    assert read(db=db, workers=2) == first
    assert logged() == read_once


# the same file twice is read once, also when two workers could read it at the same time (D95)
@pytest.mark.parametrize("with_cache", [False, True], ids=["no cache", "cache"])
def test_workers_read_the_same_file_once(tmp_path, corpus, logged, with_cache):
    db = open_cache(tmp_path / "data" / "cache.db") if with_cache else None
    docs = corpus({f"{i}/notes.txt": NOTES for i in range(6)})(db=db, workers=4)
    assert texts(docs) == [(f"{i}/notes.txt", NOTES) for i in range(6)]
    assert logged() == ["notes.txt"]


# also a file inside an archive that is also outside, and the same file twice inside
def test_workers_inside_archives_read_each_file_once(corpus, logged):
    corpus(ARCHIVES)(workers=3)
    assert sorted(logged()) == ["deep.md", "deep.txt", "notes.txt", "other.md", "twice.txt", "x.txt"]


# --- where and when each file is read ---

# the workers run at low priority, 10 steps nicer than this process (19 is the most there is); files inside archives
# are read in the workers too
def test_workers_run_at_low_priority(corpus, fork, monkeypatch):
    monkeypatch.setitem(PARSERS, ".txt", lambda path: str(os.nice(0)))
    mine = os.nice(0)
    nicer = str(min(mine + 10, 19))
    docs = corpus({"a.txt": "x", "work.zip": zip_bytes({"b.txt": "y", "inner.zip": zip_bytes({"c.txt": "z"})})})(workers=1)
    assert texts(docs) == [("a.txt", nicer), ("work.zip/b.txt", nicer), ("work.zip/inner.zip/c.txt", nicer)]
    assert os.nice(0) == mine  # this process keeps its priority


# without workers everything is read in this process
def test_without_workers_reads_in_this_process(corpus, reads):
    corpus({"notes.txt": NOTES})()
    assert reads == ["notes.txt"]


# cheap files first and OCR last; each document goes into the cache as soon as it is read, so the cheap ones
# are saved while the OCR still runs (the OCR reader of the test waits to see notes.txt in the cache)
@pytest.mark.parametrize("files, cheap, scans", [
    ({"a.pdf": b"%PDF-1.4 fake", "b.png": b"fake png", "notes.txt": NOTES, "z.md": "# Title"}, ["notes.txt", "z.md"],
     ["a.pdf", "b.png"]),
    ({"work.zip": zip_bytes({"a.pdf": "%PDF-1.4 fake", "notes.txt": NOTES})}, ["notes.txt"], ["work.zip/a.pdf"]),
], ids=["files", "inside an archive"])
def test_cheap_files_first_and_saved_before_the_ocr(tmp_path, corpus, db, logged, monkeypatch, files, cheap, scans):
    notes = ScannedFile(root_id="root_0", abs_path=Path("notes.txt"), rel_path=Path("notes.txt"), size=0, mtime=0.0,
                        sha256=hashlib.sha256(NOTES.encode("utf-8")).hexdigest())

    def ocr_reader(file, ocr):
        for _ in range(100):  # up to 5 seconds
            if get_cached(open_cache(tmp_path / "data" / "cache.db"), notes) is not None:
                return "notes.txt was saved", True
            time.sleep(0.05)
        return "notes.txt was not saved", True
    for ext in (".pdf", ".png"):
        monkeypatch.setitem(OCR_PARSERS, ext, ocr_reader)
    found = dict(texts(corpus(files)(db=db, workers=1)))
    assert logged() == cheap
    assert {path: found[path] for path in scans} == dict.fromkeys(scans, "notes.txt was saved")
    assert NOTES in found.values()


# --- progress while the workers read (D95): (done, total, where) after each file ---

def test_progress_of_the_workers(corpus, db, logged):
    read = corpus({"a.txt": "a", "b.txt": "b", "c.md": "# c", "copy/a.txt": "a"})
    calls = []
    read(db=db, workers=2, progress=lambda *call: calls.append(call))
    assert calls == [(1, 3, ""), (2, 3, ""), (3, 3, "")]  # the copy is read once
    calls.clear()
    read(db=db, workers=2, progress=lambda *call: calls.append(call))
    assert calls == []  # nothing to read the second time


# without workers there is nothing to count
def test_no_progress_without_workers(corpus):
    calls = []
    corpus({"a.txt": "a"})(progress=lambda *call: calls.append(call))
    assert calls == []


# the files inside an archive have their own count; the line names the archive,
# so the count of the archive is not taken for the count of the whole corpus
def test_progress_inside_an_archive_names_it(corpus, db, logged):
    calls = []
    corpus({"a.txt": "a", "pack.zip": zip_bytes({"in/x.txt": "x", "in/y.txt": "y"}),
            "nested.zip": zip_bytes({"deep.zip": zip_bytes({"z.txt": "z"})})})(
        db=db, workers=2, progress=lambda *call: calls.append(call))
    assert calls[0] == (1, 1, "")
    assert sorted(calls[1:]) == [(1, 1, "nested.zip/deep.zip"), (1, 2, "pack.zip"), (2, 2, "pack.zip")]


# --- what is said about the files inside archives ---

# what the scanner ignores inside an archive is counted too, with the path of the archive in front (D99)
def test_read_files_gives_what_was_ignored_inside_archives(tmp_path):
    write(tmp_path / "corpus", {"notes.txt": NOTES, "work.zip": zip_bytes({"a.txt": "Α.", "Thumbs.db": "x", ".git/config": "x"})})
    config = CorpusConfig(roots=[tmp_path / "corpus"])
    ignored = []
    docs = read_files(scan(config).files, config, ignored=ignored)
    assert [str(d.file_path) for d in docs] == ["notes.txt", "work.zip/a.txt"]
    assert sorted((str(p), reason) for p, reason in ignored) == [("work.zip/.git", "ignored_dir"), ("work.zip/Thumbs.db", "ignored_file")]


# a file inside an archive that cannot be read is named with the archive in front, as the user can find it
# (the warning comes before the document gets its path, so the path must be right from the start)
@pytest.mark.parametrize("workers", [None, 2], ids=["here", "in workers"])
def test_warning_inside_an_archive_names_the_archive(corpus, fork, caplog, workers):
    read = corpus({
        "pack.zip": zip_bytes({"inner/table.txt": b"\x00\xff\x00" * 50, "inner/ok.txt": NOTES}),
        "nested.zip": zip_bytes({"deep.zip": zip_bytes({"t.txt": b"\x00\x01" * 50})}),
    })
    with caplog.at_level(logging.WARNING):
        docs = read(workers=workers)
    assert dict(statuses(docs)) == {"pack.zip/inner/table.txt": "failed", "pack.zip/inner/ok.txt": "ok",
                                    "nested.zip/deep.zip/t.txt": "failed"}
    assert {doc.root_id for doc in docs} == {"root_0"}
    if workers is None:  # the workers log in their own processes, where caplog does not reach
        assert sorted(caplog.messages) == ["cannot parse nested.zip/deep.zip/t.txt: not a text file",
                                           "cannot parse pack.zip/inner/table.txt: not a text file"]
