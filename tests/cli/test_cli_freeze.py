# the freeze and verify commands: the frozen list of corpus files (D127)
import os

import pytest

from helpers.cli import cli, corpus_setup, fails, run
from helpers.files import CODE, NOTES, write
from rag_fs.config import CorpusConfig
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.snapshot import build_snapshot, read_snapshot

FROZEN = {"notes.txt": NOTES, "b.md": "# Title", "Έγγραφα/main.py": CODE, ".git/config": "[core]", "Thumbs.db": b"\x00"}


# corpus_setup() with the snapshot in out/data too, so a test never writes in the real data/
def frozen_setup(tmp_path, files=FROZEN):
    root, data, yaml_file = corpus_setup(tmp_path, files)
    snap = data / "corpus_manifest.json"
    with open(yaml_file, "a", encoding="utf-8") as f:
        f.write(f"  snapshot: \"{snap.as_posix()}\"\n")
    return root, snap, yaml_file


# freeze writes the snapshot where the yaml says: every scanned file, nothing that was ignored
def test_freeze_writes_the_snapshot(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    cli("freeze", yaml_file)
    saved = read_snapshot(snap)
    assert saved["files"] == build_snapshot(scan(CorpusConfig(roots=[root])).files)["files"]
    assert sorted(e["path"] for e in saved["files"]) == ["b.md", "notes.txt", "Έγγραφα/main.py"]
    out = capsys.readouterr().out
    assert "3 files" in out and saved["digest"] in out


# the summary has numbers and the digest, never file names (they are personal, D99)
def test_freeze_output_has_no_file_names(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    out = run(capsys, "freeze", yaml_file).out
    assert "notes.txt" not in out and "main.py" not in out and "Έγγραφα" not in out


# freezing twice stops and keeps the first snapshot; --force replaces it
def test_freeze_twice(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    cli("freeze", yaml_file)
    write(root, {"new.txt": "new"})
    assert "--force" in fails(capsys, "freeze", yaml_file)
    assert read_snapshot(snap)["count"] == 3
    cli("freeze", yaml_file, "--force")
    assert read_snapshot(snap)["count"] == 4


# without roots there is nothing to freeze: a message, not an empty snapshot
def test_freeze_without_roots(tmp_path):
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(f"ingest:\n  snapshot: \"{(tmp_path / 's.json').as_posix()}\"\n", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        cli("freeze", yaml_file)
    assert stop.value.code != 0
    assert not (tmp_path / "s.json").exists()


# nothing changed: verify says so and ends normally
def test_verify_same(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    run(capsys, "freeze", yaml_file)
    out = run(capsys, "verify", yaml_file).out
    assert "same" in out.lower() and "3 files" in out


# only the modification time changed: the content is the same, so it is not a change
def test_verify_ignores_a_new_time(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    cli("freeze", yaml_file)
    os.utime(root / "notes.txt", (1_000_000, 1_000_000))
    assert "same" in run(capsys, "verify", yaml_file).out.lower()


# a changed, a new and a removed file: verify gives the counts, no names, and exit code 1
def test_verify_reports_changes(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    run(capsys, "freeze", yaml_file)
    (root / "notes.txt").write_text("changed", encoding="utf-8")
    (root / "b.md").unlink()
    write(root, {"new.txt": "new", "other.md": "x"})
    with pytest.raises(SystemExit) as stop:
        cli("verify", yaml_file)
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "added 2" in out and "removed 1" in out and "changed 1" in out
    assert "notes.txt" not in out and "new.txt" not in out


# --list also prints which files, one per line, for the person who owns them
def test_verify_list(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    run(capsys, "freeze", yaml_file)
    (root / "Έγγραφα" / "main.py").write_text("changed", encoding="utf-8")
    write(root, {"new.txt": "new"})
    with pytest.raises(SystemExit):
        cli("verify", yaml_file, "--list")
    out = capsys.readouterr().out
    assert "changed: root_0/Έγγραφα/main.py" in out and "added: root_0/new.txt" in out


# verify before freeze: a message that says to freeze first
def test_verify_before_freeze(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    assert "freeze" in fails(capsys, "verify", yaml_file)


# a snapshot edited by hand is refused with a message, not a traceback
def test_verify_edited_snapshot(tmp_path, capsys):
    root, snap, yaml_file = frozen_setup(tmp_path)
    cli("freeze", yaml_file)
    text = snap.read_text(encoding="utf-8")
    first = read_snapshot(snap)["files"][0]["sha256"]
    snap.write_text(text.replace(first, "0" * 64), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        cli("verify", yaml_file)
    assert stop.value.code not in (0, 1)
    assert "digest" in capsys.readouterr().err
