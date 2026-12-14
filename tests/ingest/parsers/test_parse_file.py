# parse_file: the type, the status and the text of every kind of file, and what happens when it cannot be read
import datetime
import json
import logging
import os
from pathlib import Path

import docx
import pytest

from helpers.cases import cases
from helpers.parsing import built, parse_all, parse_one
from rag_fs.config import CorpusConfig
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.parsers import parse_file

ALLOWED_STATUSES = {"ok", "ocr", "empty", "failed", "unsupported"}
ALLOWED_CONTENT_TYPES = {"prose", "code", "tabular", "binary"}


# rtf (\\u) and json write a character beyond 16 bits as two halves; a half alone cannot be saved as utf-8,
# so parse_file joins the halves and turns a half alone into the replacement character
def notebook_bytes(text):
    cell = {"cell_type": "markdown", "metadata": {}, "source": [text]}
    return json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}).encode()


SMILE, HIGH, LOW, BAD = chr(0x1F600), chr(0xD83D), chr(0xDE00), chr(0xFFFD)
HALVES = {
    "rtf emoji in two halves": ("smile.rtf", rb"{\rtf1\ansi Smile \u-10179?\u-8704? end\par}", "Smile " + SMILE + " end"),
    "rtf first half alone": ("half.rtf", rb"{\rtf1\ansi A\u-10179?B\par}", "A" + BAD + "B"),
    "rtf halves the wrong way": ("back.rtf", rb"{\rtf1\ansi A\u-8704?\u-10179?B\par}", "A" + BAD + BAD + "B"),
    "rtf half at the end": ("end.rtf", rb"{\rtf1\ansi A\u-10179?}", "A" + BAD),
    "notebook emoji in two halves": ("smile.ipynb", notebook_bytes("A" + SMILE + "B"), "A" + SMILE + "B"),
    "notebook half alone": ("half.ipynb", notebook_bytes("A" + HIGH + "B"), "A" + BAD + "B"),
    "notebook second half alone": ("low.ipynb", notebook_bytes("A" + LOW + "B"), "A" + BAD + "B"),
}


@cases("name, data, expected", HALVES)
def test_parse_file_joins_halves_of_characters(tmp_path, name, data, expected):
    doc = parse_one(tmp_path, name, data)
    assert ascii(doc.raw_text) == ascii(expected)  # ascii: a half alone in a failure message breaks pytest
    doc.raw_text.encode("utf-8")  # it can be saved


# a small corpus with one file for each case parse_file has to handle
@pytest.fixture
def docs(tmp_path):
    return parse_all(tmp_path, {
        "notes.txt": "Γεια\r\nσου\rκόσμε".encode("utf-8"),
        "main.py": b"print(1)\n",
        "blank.md": b"  \n\n",
        "empty.txt": b"",
        "data.zip": b"PK\x03\x04",
        "fake.txt": b"ELF\x00\x00\x01",
        "Makefile": b"all:\n\tgcc a.c\n",
        "weird.xyz": bytes(range(256)) * 4,
        "old.txt": "Λογαριασμός ρεύματος".encode("cp1253"),
    })


# status, content type and text for each file (None = not checked)
@pytest.mark.parametrize("name, status, content_type, text", [
    ("notes.txt", "ok", "prose", "Γεια\nσου\nκόσμε"),        # line endings normalized
    ("main.py", "ok", "code", None),
    ("blank.md", "empty", None, None),                       # whitespace only
    ("empty.txt", "empty", None, None),                      # 0 bytes
    ("data.zip", "unsupported", "binary", ""),               # known binary extension
    ("fake.txt", "failed", "prose", ""),                     # known text extension, binary inside
    ("weird.xyz", "unsupported", "binary", None),            # unknown extension, binary inside
    ("Makefile", "ok", None, "all:\n\tgcc a.c\n"),           # no extension, read as text
    ("old.txt", None, None, "Λογαριασμός ρεύματος"),         # old Greek encoding
])
def test_parse_file_status_type_and_text(docs, name, status, content_type, text):
    doc = docs[name]
    if status is not None:
        assert doc.parse_status == status
    if content_type is not None:
        assert doc.content_type == content_type
    if text is not None:
        assert doc.raw_text == text


# more code extensions: c++ headers, shaders, yacc/lex, assembly, build and shell scripts, other languages
@pytest.mark.parametrize("name", [
    "vec.hpp", "vec.hh", "vec.hxx", "vec.cc", "vec.cxx", "vec.inl",
    "light.hlsl", "light.glsl", "light.shader", "light.cginc", "light.compute", "light.frag", "light.vert",
    "parser.y", "lexer.l", "boot.asm", "start.s", "tools.cmake",
    "run.bat", "run.cmd", "run.ps1", "init.lua", "tool.pl", "Main.scala", "build.kts", "view.mm",
])
def test_more_code_extensions(tmp_path, name):
    doc = parse_one(tmp_path, name, b"int x = 1;\n")
    assert doc.content_type == "code"
    assert doc.raw_text == "int x = 1;\n"


# a file with no extension (Makefile) gets ext ""
def test_file_without_extension_has_an_empty_ext(docs):
    assert docs["Makefile"].ext == ""


# parse_file never makes up a status or a content type
def test_only_known_labels_are_used(docs):
    for doc in docs.values():
        assert doc.parse_status in ALLOWED_STATUSES
        assert doc.content_type in ALLOWED_CONTENT_TYPES


# path, root and hash in the Document are the ones the scanner found
def test_document_fields_come_from_the_scanned_file(tmp_path):
    root = tmp_path / "corpus"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "a.txt").write_text("hello")
    scanned = scan(CorpusConfig(roots=[root])).files[0]

    doc = parse_file(scanned)

    assert doc.file_path == Path("sub/a.txt")
    assert doc.root_id == scanned.root_id
    assert doc.sha256 == scanned.sha256
    assert doc.ext == ".txt"


# a file that can't be parsed is logged and marked failed
def test_failure_is_logged_not_raised(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        doc = parse_one(tmp_path, "fake.txt", b"\x00\x01\x02")

    assert doc.parse_status == "failed"
    assert "fake.txt" in caplog.text


# the warning names the file once, as the user knows it: no folder of the disk or temp folder of an archive
def test_failure_warning_has_no_folder(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        parse_one(tmp_path, "fake.txt", b"\x00\x01\x02")
    assert caplog.messages == ["cannot parse fake.txt: not a text file"]


# the date of the file is kept even when it fails or is unsupported
@pytest.mark.parametrize("name, data", [
    ("notes.txt", "Γεια".encode()),        # read fine
    ("broken.docx", b"not a zip"),         # failed: the date must still be there
    ("song.mp3", b"\x00\x01"),             # unsupported: the date must still be there
])
def test_parse_file_keeps_the_last_modified_time(tmp_path, name, data):
    root = tmp_path / "corpus"
    root.mkdir()
    f = root / name
    f.write_bytes(data)
    when = datetime.datetime(2024, 3, 1, 14, 30).timestamp()
    os.utime(f, (when, when))   # (access time, modification time)

    doc = parse_file(scan(CorpusConfig(roots=[root])).files[0])

    assert doc.last_modified == when


# REPORT.DOCX is read like report.docx
def test_parse_file_reads_upper_case_extensions(tmp_path):
    d = docx.Document()
    d.add_paragraph("Αναφορά")
    data = built(tmp_path, "base.docx", lambda f: d.save(str(f)))

    doc = parse_one(tmp_path, "REPORT.DOCX", data)

    assert doc.parse_status == "ok"
    assert doc.raw_text == "Αναφορά"


# programs in the alpha language of the compiler course are code, so nothing in them is changed
@pytest.mark.parametrize("name", ["test1.asc", "queue.alpha", "MAIN.ASC"])
def test_alpha_files_are_code(tmp_path, name):
    program = 'x = "µ";\nprint("΄Α", x);\n'
    doc = parse_one(tmp_path, name, program.encode())
    assert (doc.content_type, doc.raw_text) == ("code", program)


# inputs and outputs of the compiler tests stay plain text
@pytest.mark.parametrize("name", ["test1.in", "test1.out"])
def test_compiler_inputs_and_outputs_are_text(tmp_path, name):
    assert parse_one(tmp_path, name, b"quad 1: assign x 5\n").content_type == "prose"


# a binary file with an extension we do not know is unsupported quietly: it is not a failure, and hundreds of
# warnings for them hide the real failures (a parser we have that breaks is still logged, see above)
def test_unknown_binary_is_not_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        doc = parse_one(tmp_path, "r.0.0.mca", b"\x00\x01\x02" * 100)
    assert doc.parse_status == "unsupported"
    assert caplog.records == []


# 3D models and icons written as text are numbers, not content: binary, found by their name only
@pytest.mark.parametrize("name", ["model.obj", "model.mtl", "model.fbx", "model.dae", "model.stl", "scene.blend", "scene.usd",
                                  "icon.xpm", "icon.xbm"])
def test_models_and_icons_are_binary(tmp_path, name):
    doc = parse_one(tmp_path, name, b"v 0.0 1.0 2.0\nv 1.0 2.0 3.0\nf 1 2 3\n")
    assert (doc.parse_status, doc.content_type, doc.raw_text) == ("unsupported", "binary", "")
