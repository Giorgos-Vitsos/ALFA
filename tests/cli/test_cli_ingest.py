# the ingest and scan commands
import re
import time
from pathlib import Path

import pytest

from helpers.cli import cli, corpus_setup, run
from helpers.files import CODE, NOTES, write, zip_bytes
from helpers.parsing import read_all
from rag_fs.config import CorpusConfig
from rag_fs.ingest import file_scanner
from rag_fs.ingest.cache import get_cached, open_cache
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.pipeline import read_files
from rag_fs.logs import progress
from rag_fs.models import Document, load_jsonl

CORPUS = {
    "notes.txt": NOTES, "b.md": "# Title", "main.py": CODE, "empty.txt": "", "broken.zip": "not a zip",
    "image.class": b"\xca\xfe\xba\xbe", "work.zip": zip_bytes({"in/inside.txt": "Μέσα."}),
    ".git/config": "[core]", "Thumbs.db": b"\x00\x01",
}


# the documents of the corpus are saved as JSONL where the yaml says, the same as read_files gives
def test_ingest_saves_the_documents(tmp_path, fork):
    root, data, yaml_file = corpus_setup(tmp_path, CORPUS)
    cli("ingest", yaml_file)
    assert load_jsonl(Document, data.parent / "docs" / "documents.jsonl") == read_all(CorpusConfig(roots=[root]))


# the cache is where the yaml says, and has what was read
def test_ingest_keeps_the_cache(tmp_path, fork):
    root, data, yaml_file = corpus_setup(tmp_path, CORPUS)
    cli("ingest", yaml_file)
    notes = next(f for f in scan(CorpusConfig(roots=[root])).files if f.rel_path.name == "notes.txt")
    found = get_cached(open_cache(data / "cache.db"), notes)
    assert found is not None and found.raw_text == NOTES


# the second ingest reads nothing
def test_ingest_twice_reads_once(tmp_path, logged):
    root, data, yaml_file = corpus_setup(tmp_path, CORPUS)
    cli("ingest", yaml_file)
    first = logged()
    cli("ingest", yaml_file)
    assert sorted(first) == ["b.md", "empty.txt", "inside.txt", "notes.txt"]
    assert logged() == first


# --rebuild with extensions reads those again, written in any way: .txt, txt, TXT
@pytest.mark.parametrize("ext", [".txt", "txt", "TXT", ".Txt"])
def test_ingest_rebuild_some_extensions(tmp_path, logged, ext):
    root, data, yaml_file = corpus_setup(tmp_path, CORPUS)
    cli("ingest", yaml_file)
    first = len(logged())
    cli("ingest", yaml_file, "--rebuild", ext)
    assert sorted(logged()[first:]) == ["empty.txt", "inside.txt", "notes.txt"]


# --rebuild with two extensions, and --rebuild alone reads everything again
@pytest.mark.parametrize("more, again", [(["--rebuild", "txt", ".md"], ["b.md", "empty.txt", "inside.txt", "notes.txt"]),
                                         (["--rebuild"], ["b.md", "empty.txt", "inside.txt", "notes.txt"])],
                         ids=["two extensions", "everything"])
def test_ingest_rebuild(tmp_path, logged, more, again):
    root, data, yaml_file = corpus_setup(tmp_path, CORPUS)
    cli("ingest", yaml_file)
    first = len(logged())
    cli("ingest", yaml_file, *more)
    assert sorted(logged()[first:]) == again


# the summary: documents by status, by extension, and what the scanner ignored and why (only numbers)
def test_ingest_summary(tmp_path, fork, capsys):
    root, data, yaml_file = corpus_setup(tmp_path, CORPUS)
    lines = run(capsys, "ingest", yaml_file).out.splitlines()
    for line in ["Documents 7", "ok 4", "empty 1", "failed 1", "unsupported 1",
                 ".txt ok 2, empty 1", ".md ok 1", ".py ok 1", ".zip failed 1", ".class unsupported 1",
                 "Ignored 2", "ignored_dir 1", "ignored_file 1"]:
        assert line in lines
    assert "ocr 0" not in lines  # statuses with no documents are not shown


# the last line: how long all of it took, in seconds
def test_ingest_time(tmp_path, fork, capsys, monkeypatch):
    def slow(*args, **more):
        time.sleep(0.4)
        return read_files(*args, **more)
    monkeypatch.setattr("rag_fs.ingest.pipeline.read_files", slow)
    root, data, yaml_file = corpus_setup(tmp_path, {"a.txt": "a"})
    found = re.fullmatch(r"took (\d+\.\d) s", run(capsys, "ingest", yaml_file).out.splitlines()[-1])
    assert found and 0.4 <= float(found[1]) < 10


# the summary has no names of files: it is safe to share
def test_ingest_summary_has_no_file_names(tmp_path, fork, capsys):
    root, data, yaml_file = corpus_setup(tmp_path, {"secret-plans.txt": NOTES, "private.zip": "not a zip",
                                             "hidden-photos/Thumbs.db": b"\x00", "hidden-git/.git/config": "x"})
    out = run(capsys, "ingest", yaml_file).out
    assert "secret" not in out and "private" not in out and "hidden" not in out and str(root) not in out
    assert "Ignored 2" in out.splitlines()  # the ignored files are counted, not named


# while it reads, it shows how many files of how many are done (on stderr, so the summary stays clean)
def test_ingest_shows_progress(tmp_path, fork, capsys):
    root, data, yaml_file = corpus_setup(tmp_path, {"a.txt": "a", "b.txt": "b", "c.txt": "c"})
    err = run(capsys, "ingest", yaml_file).err
    assert "3/3" in err


# the folders of the outputs are made if they are missing
def test_ingest_makes_the_folders(tmp_path, fork):
    root, data, yaml_file = corpus_setup(tmp_path, CORPUS)
    assert not data.parent.exists()
    cli("ingest", yaml_file)
    assert (data.parent / "docs" / "documents.jsonl").is_file() and (data / "cache.db").is_file()


# a yaml without roots has nothing to read: it stops with a message instead of reading nothing
def test_ingest_without_roots(tmp_path):
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        cli("ingest", yaml_file)
    assert stop.value.code != 0


# the scanner report is still there, as "scan"
def test_scan_command(tmp_path, capsys):
    root = tmp_path / "corpus"
    write(root, {"a.txt": "a", "b.py": "b", ".git/config": "x"})
    out = run(capsys, "scan", root).out
    assert "Found 2 files" in out and "ignored_dir \t 1" in out


# a command that does not exist, or no command, stops with the usage
@pytest.mark.parametrize("argv", [["nothing"], []], ids=["unknown", "none"])
def test_cli_without_a_known_command(argv):
    with pytest.raises(SystemExit) as stop:
        cli(*argv)
    assert stop.value.code != 0


# the ingest hashes again only the files that changed (D95)


@pytest.fixture
def hashed(monkeypatch):
    names = []
    real = file_scanner.file_sha256
    def counted(path):
        names.append(Path(path).name)
        return real(path)
    monkeypatch.setattr(file_scanner, "file_sha256", counted)
    return names


# the second ingest opens no file of the corpus; a file that changed is hashed and read again
def test_ingest_hashes_only_what_changed(tmp_path, logged, hashed):
    root, data, yaml_file = corpus_setup(tmp_path, {"notes.txt": NOTES, "b.md": "# Title", "work.zip": zip_bytes({"in.txt": "Μέσα."})})
    cli("ingest", yaml_file)
    hashed.clear()
    reads = len(logged())
    cli("ingest", yaml_file)
    assert [name for name in hashed if name != "in.txt"] == []  # the files inside an archive are in a new temp folder every time
    (root / "notes.txt").write_text("Άλλες σημειώσεις.", encoding="utf-8")
    hashed.clear()
    cli("ingest", yaml_file)
    assert [name for name in hashed if name != "in.txt"] == ["notes.txt"]
    assert logged()[reads:] == ["notes.txt"]
    docs = {str(d.file_path): d.raw_text for d in load_jsonl(Document, data.parent / "docs" / "documents.jsonl")}
    assert docs["notes.txt"] == "Άλλες σημειώσεις."


# a new file is hashed, and a file that is gone is not in the documents
def test_ingest_new_and_removed_files(tmp_path, logged, hashed):
    root, data, yaml_file = corpus_setup(tmp_path, {"notes.txt": NOTES, "old.txt": "Παλιό."})
    cli("ingest", yaml_file)
    (root / "old.txt").unlink()
    (root / "new.txt").write_text("Νέο.", encoding="utf-8")
    hashed.clear()
    cli("ingest", yaml_file)
    assert hashed == ["new.txt"]
    docs = [str(d.file_path) for d in load_jsonl(Document, data.parent / "docs" / "documents.jsonl")]
    assert docs == ["new.txt", "notes.txt"]


# the summary counts what was ignored inside archives too, still without names (D99)
def test_ingest_summary_counts_ignored_inside_archives(tmp_path, fork, capsys):
    root, data, yaml_file = corpus_setup(tmp_path, {"notes.txt": NOTES, "Thumbs.db": "x",
                                             "work.zip": zip_bytes({"a.txt": "Α.", "desktop.ini": "x", ".git/config": "x"})})
    out = run(capsys, "ingest", yaml_file).out
    lines = out.splitlines()
    assert "Ignored 3" in lines and "ignored_file 2" in lines and "ignored_dir 1" in lines
    assert "desktop" not in out and ".git" not in out


# the progress line is cleared before it is written again, so a shorter line leaves nothing of a longer one
def test_progress_line_is_cleared(tmp_path, fork, capsys):
    root, data, yaml_file = corpus_setup(tmp_path, {"a.txt": "a", "b.txt": "b"})
    err = run(capsys, "ingest", yaml_file).err
    assert "\r\x1b[Kread 2/2 files" in err


# inside an archive the line says which one
def test_progress_line_names_the_archive(capsys):
    show = progress("read", "files")
    show(3, 40, "notes/old.zip")
    show(5, 9, "")
    assert capsys.readouterr().err == "\r\x1b[Kread 3/40 files in notes/old.zip\r\x1b[Kread 5/9 files"
