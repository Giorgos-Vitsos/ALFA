# cutting a document into chunks: its sections, every type of file, and the naive strategy
import re
from pathlib import Path, PureWindowsPath

import pytest

from helpers.cases import cases
from helpers.chunks import chunks_of, document, FENCE, FUNCTIONS, LONG, MIXED, numbered, TABLE
from rag_fs.config import ChunkingConfig
from rag_fs.ingest import chunker, code_splitter
from rag_fs.ingest.chunker import chunk_doc, length_stats, make_chunk, split_sections
from rag_fs.ingest.splitters import split_windows
from rag_fs.models import Chunk


def sections(text):
    return [(text[start:end], title) for start, end, title in split_sections(text)]


CHAPTER = "# Κεφάλαιο 2\nκ\n## 2.1 Εισαγωγή\nε\n## 2.2 Μέθοδος\nμ"

# (text, [(text of the section, its titles)])
SECTION_CASES = {
    "no headings is one section": ("Κείμενο.\nΚαι άλλο.", [("Κείμενο.\nΚαι άλλο.", "")]),
    "empty text has no sections": ("", []),
    "only spaces has no sections": ("  \n\n \t", []),
    "headings split the text": ("# Α\nα\n\n# Β\nβ", [("# Α\nα", "Α"), ("# Β\nβ", "Β")]),
    "text before the first heading": ("Πρόλογος\n\n# Α\nα", [("Πρόλογος", ""), ("# Α\nα", "Α")]),
    "spaces before the first heading are not a section": ("\n\n  \n# Α\nα", [("# Α\nα", "Α")]),
    "spaces around a section are left out": ("# Α\nα  \n\n\n# Β\nβ\n\n", [("# Α\nα", "Α"), ("# Β\nβ", "Β")]),
    "spaces at the start of the text are left out": ("\n  Κείμενο\n# Α\nα", [("Κείμενο", ""), ("# Α\nα", "Α")]),
    "path of titles": (CHAPTER, [("# Κεφάλαιο 2\nκ", "Κεφάλαιο 2"),
                                 ("## 2.1 Εισαγωγή\nε", "Κεφάλαιο 2 > 2.1 Εισαγωγή"),
                                 ("## 2.2 Μέθοδος\nμ", "Κεφάλαιο 2 > 2.2 Μέθοδος")]),
    "back to a higher level": ("# Α\n## Β\n### Γ\nγ\n# Δ\nδ",
                               [("# Α\n## Β\n### Γ\nγ", "Α > Β > Γ"), ("# Δ\nδ", "Δ")]),
    "a level is skipped": ("# Α\n### Β\nβ\n## Γ\nγ", [("# Α\n### Β\nβ", "Α > Β"), ("## Γ\nγ", "Α > Γ")]),
    "starts below the top level": ("## Α\nα\n# Β\nβ\n## Γ\nγ", [("## Α\nα", "Α"), ("# Β\nβ", "Β"), ("## Γ\nγ", "Β > Γ")]),
    "heading with nothing under it is still a section": (
        "# Slide 1: Αρχή\n\n# Slide 2\n\nκείμενο", [("# Slide 1: Αρχή", "Slide 1: Αρχή"), ("# Slide 2\n\nκείμενο", "Slide 2")]),
    "sheets": ("# Sheet: Έξοδα\nΜήνας: Μάρτιος; Ποσό: 54\n\n# Sheet: Έσοδα\nΜήνας: Μάιος; Ποσό: 900",
               [("# Sheet: Έξοδα\nΜήνας: Μάρτιος; Ποσό: 54", "Sheet: Έξοδα"),
                ("# Sheet: Έσοδα\nΜήνας: Μάιος; Ποσό: 900", "Sheet: Έσοδα")]),
    "heading at the very end": ("α\n# Τέλος", [("α", ""), ("# Τέλος", "Τέλος")]),
    "spaces around the title": ("#   Τίτλος  \nα", [("#   Τίτλος  \nα", "Τίτλος")]),
    "six hashes is a heading": ("###### Βαθιά\nβ", [("###### Βαθιά\nβ", "Βαθιά")]),
    # not headings (L37 and others): the whole text stays one section without a title
    "seven hashes": ("α\n####### όχι", [("α\n####### όχι", "")]),
    "column named #": ("#: 1; Όνομα: Μαρία\n#: 2; Όνομα: Νίκος", [("#: 1; Όνομα: Μαρία\n#: 2; Όνομα: Νίκος", "")]),
    "hashtag": ("#ΗΥ252 σημειώσεις", [("#ΗΥ252 σημειώσεις", "")]),
    "hash in the middle of a line": ("Βαθμός # 1\nκαι C# κώδικας", [("Βαθμός # 1\nκαι C# κώδικας", "")]),
    "hash after spaces": ("α\n  # όχι", [("α\n  # όχι", "")]),
    "tab after the hash": ("α\n#\tόχι", [("α\n#\tόχι", "")]),
    "hash and space with no title": ("α\n# \nβ", [("α\n# \nβ", "")]),
    # only \n breaks a line: pdftotext puts \x0c between pages, and offsets must match the text (D10)
    "form feed is not a line break": ("α\x0c# όχι\nβ", [("α\x0c# όχι\nβ", "")]),
    # code between ``` lines (D105): what looks like a heading there is a comment
    "comment inside code": (f"# Α\n{FENCE}python\n# load data\nx = 1\n{FENCE}\nα",
                            [(f"# Α\n{FENCE}python\n# load data\nx = 1\n{FENCE}\nα", "Α")]),
    "heading after the code": (f"# Α\n{FENCE}\n# όχι\n{FENCE}\n## Β\nβ",
                               [(f"# Α\n{FENCE}\n# όχι\n{FENCE}", "Α"), ("## Β\nβ", "Α > Β")]),
    "two code blocks": (f"{FENCE}\n# x\n{FENCE}\n# Α\n{FENCE}py\n# y\n{FENCE}",
                        [(f"{FENCE}\n# x\n{FENCE}", ""), (f"# Α\n{FENCE}py\n# y\n{FENCE}", "Α")]),
    "code that is never closed": (f"# Α\n{FENCE}\n# όχι\n## ούτε αυτό", [(f"# Α\n{FENCE}\n# όχι\n## ούτε αυτό", "Α")]),
    "only a bare ``` closes the code": (f"{FENCE}\n# όχι\n{FENCE}python\n# ακόμα όχι\n{FENCE}\n# Α\nα",
                                        [(f"{FENCE}\n# όχι\n{FENCE}python\n# ακόμα όχι\n{FENCE}", ""), ("# Α\nα", "Α")]),
    "``` in the middle of a line is not code": (f"# Α\nγράψε {FENCE} εδώ\n# Β\nβ",
                                                [(f"# Α\nγράψε {FENCE} εδώ", "Α"), ("# Β\nβ", "Β")]),
}


@cases("text, expected", SECTION_CASES)
def test_split_sections(text, expected):
    assert sections(text) == expected


# for every text: the sections are in order, do not overlap, have no spaces at their edges,
# and together cover every character that is not a space
@pytest.mark.parametrize("text", [LONG] + [text for text, _ in SECTION_CASES.values()])
def test_split_sections_covers_the_text(text):
    found = split_sections(text)
    covered = [False] * len(text)
    last_end = 0
    for start, end, _ in found:
        assert last_end <= start < end <= len(text)
        assert text[start:end] == text[start:end].strip()
        covered[start:end] = [True] * (end - start)
        last_end = end
    assert all(covered[i] for i, char in enumerate(text) if not char.isspace())


# (text, title, index_text of the chunk text[5:12])
HEADER_CASES = {
    "file and section": ("πριν κείμενο μετά", "Α > Β", "File: notes/os.md\nSection: Α > Β\n\nκείμενο"),
    "no title gives no section line": ("πριν κείμενο μετά", "", "File: notes/os.md\n\nκείμενο"),
}


@cases("text, title, expected", HEADER_CASES)
def test_make_chunk(text, title, expected):
    doc = document(text, content_type="tabular")
    assert make_chunk(doc, 5, 12, title, "naive") == Chunk(
        chunk_id="notes/os.md#5-12", file_path=Path("notes/os.md"), char_start=5, char_end=12, text="κείμενο",
        index_text=expected, content_type="tabular", chunk_strategy="naive")


# stored paths always use / (D11), also for a path that comes from Windows
def test_make_chunk_writes_the_path_with_slashes():
    doc = document("κείμενο")
    # on Windows a Path is a WindowsPath; PureWindowsPath lets the test do the same on Linux
    doc.file_path = PureWindowsPath("Μαθήματα\\ΗΥ252\\os.md")  # pyright: ignore[reportAttributeAccessIssue]
    chunk = make_chunk(doc, 0, 7, "", "content_aware")
    assert (chunk.chunk_id, chunk.index_text) == ("Μαθήματα/ΗΥ252/os.md#0-7", "File: Μαθήματα/ΗΥ252/os.md\n\nκείμενο")


# a document with no text still gives one chunk with only the header, so it is found by its path (D32)
@pytest.mark.parametrize("text, status", [("", "empty"), ("", "unsupported"), ("", "failed"), (" \n\n\t", "ok")],
                         ids=["empty", "unsupported", "failed", "only spaces"])
def test_chunk_doc_without_text(text, status):
    found = chunks_of(document(text, path="Thesis/drafts/v3.zip", content_type="prose", status=status))
    assert [(c.chunk_id, c.char_start, c.char_end, c.text, c.index_text) for c in found] == [
        ("Thesis/drafts/v3.zip#0-0", 0, 0, "", "File: Thesis/drafts/v3.zip\n\n")]


# (text, words, [(text of the chunk, its title)])
DOCUMENT_CASES = {
    "no headings is one chunk": ("Κείμενο.\nΚαι άλλο.", 400, [("Κείμενο.\nΚαι άλλο.", "")]),
    "one chunk per section, also small ones": (
        "Πρόλογος\n\n# Α\nα\n## Β\nβ", 400, [("Πρόλογος", ""), ("# Α\nα", "Α"), ("## Β\nβ", "Α > Β")]),
    "a long section is cut into windows with the same title": (
        "# Α\nα β γ δ ε ζ\n# Β\nβ", 5, [("# Α\nα β γ", "Α"), ("γ δ ε ζ", "Α"), ("# Β\nβ", "Β")]),
    "a comment in code does not start a chunk": (
        "# Α\n```\n# όχι\n```", 400, [("# Α\n```\n# όχι\n```", "Α")]),
}


def header(title, path="notes/os.md"):
    return f"File: {path}\n" + (f"Section: {title}\n" if title else "") + "\n"


@cases("text, words, expected", DOCUMENT_CASES)
def test_chunk_doc(text, words, expected):
    found = chunks_of(document(text), words=words)
    assert [(c.text, c.index_text) for c in found] == [(piece, header(title) + piece) for piece, title in expected]


# the settings of the config reach the windows
def test_chunk_doc_uses_the_config():
    text = " ".join(f"w{i}" for i in range(10))
    assert [c.text for c in chunks_of(document(text), words=4, overlap=0.5)] == [
        "w0 w1 w2 w3", "w2 w3 w4 w5", "w4 w5 w6 w7", "w6 w7 w8 w9"]
    assert [c.text for c in chunks_of(document(text))] == [text]


# every chunk points to its exact text (raw_text[char_start:char_end] == text),
# the chunks are in order with unique ids, and carry the type of the document and the strategy
@pytest.mark.parametrize("text", [LONG, MIXED, "\n\n# Α\n\nα  \n"], ids=["long", "mixed", "spaces around"])
def test_chunk_doc_points_to_the_text(text):
    doc = document(text)
    found = chunks_of(doc, words=50)
    assert found
    assert len({c.chunk_id for c in found}) == len(found)
    for i, c in enumerate(found):
        assert doc.raw_text[c.char_start:c.char_end] == c.text
        assert c.text == c.text.strip() and c.text
        assert c.chunk_id == f"notes/os.md#{c.char_start}-{c.char_end}"
        assert c.index_text.startswith("File: notes/os.md\n") and c.index_text.endswith("\n\n" + c.text)
        assert (c.file_path, c.content_type, c.chunk_strategy) == (Path("notes/os.md"), "prose", "content_aware")
        if i > 0:
            assert found[i - 1].char_start < c.char_start


# --- the naive strategy (fixed word windows for every type, for the ablation, D113) ---

def naive_chunks(text, path="notes/os.md", content_type="prose", words=400, overlap=0.2):
    return chunk_doc(document(text, path=path, content_type=content_type),
                     ChunkingConfig(strategy="naive", narrative_words=words, overlap=overlap))


# (text, path, content_type, words, [text of each chunk]): the same word windows for every type,
# without sections, rows or functions
NAIVE_CASES = {
    "headings do not start chunks": (
        "Πρόλογος\n\n# Α\nα\n## Β\nβ", "notes/os.md", "prose", 400, ["Πρόλογος\n\n# Α\nα\n## Β\nβ"]),
    "a long text is cut every few words": (
        "# Α\nα β γ δ ε ζ\n# Β\nβ", "notes/os.md", "prose", 5, ["# Α\nα β γ", "γ δ ε ζ\n#", "# Β\nβ"]),
    "rows of a table are cut": (
        "# Sheet: Α\nΜήνας: 1; Ποσό: 10\nΜήνας: 2; Ποσό: 20", "data/a.xlsx", "tabular", 6,
        ["# Sheet: Α\nΜήνας: 1; Ποσό:", "Ποσό: 10\nΜήνας: 2; Ποσό: 20"]),
    "functions are cut": (
        "def f():\n    a = 1\n    b = 2\n\ndef g():\n    c = 3", "src/app.py", "code", 6,
        ["def f():\n    a = 1\n    b", "b = 2\n\ndef g():\n    c", "c = 3"]),
}


@cases("text, path, content_type, words, expected", NAIVE_CASES)
def test_chunk_doc_naive(text, path, content_type, words, expected):
    found = naive_chunks(text, path=path, content_type=content_type, words=words)
    assert [(c.text, c.index_text) for c in found] == [(piece, header("", path) + piece) for piece in expected]
    assert {(c.content_type, c.chunk_strategy) for c in found} == {(content_type, "naive")}


# the naive windows take the words and the overlap of the config; the heading is only words, not a section
def test_chunk_doc_naive_uses_the_config():
    text = "# Α\n" + " ".join(f"w{i}" for i in range(8))
    assert [(c.text, c.index_text) for c in naive_chunks(text, words=4, overlap=0.5)] == [
        (piece, header("") + piece) for piece in ["# Α\nw0 w1", "w0 w1 w2 w3", "w2 w3 w4 w5", "w4 w5 w6 w7"]]
    assert [c.text for c in naive_chunks(text, words=4, overlap=0)] == ["# Α\nw0 w1", "w2 w3 w4 w5", "w6 w7"]


# a document with no text gives the same single chunk with only the header, marked naive
# (already true, because the empty check comes first: keep it first)
@pytest.mark.parametrize("text", ["", " \n\t"], ids=["empty", "only spaces"])
def test_chunk_doc_naive_without_text(text):
    found = naive_chunks(text, path="Thesis/drafts/v3.zip")
    assert [(c.chunk_id, c.text, c.index_text, c.chunk_strategy) for c in found] == [
        ("Thesis/drafts/v3.zip#0-0", "", "File: Thesis/drafts/v3.zip\n\n", "naive")]


# the naive strategy never parses code, so it works even when no grammar can be loaded
def test_chunk_doc_naive_does_not_parse_code(monkeypatch):
    def no_parser(language):
        raise AssertionError("the naive strategy must not parse code")
    monkeypatch.setattr(code_splitter, "code_parser", no_parser)
    monkeypatch.setattr(chunker, "use_grammars", no_parser)
    text = "def f():\n    return 1"
    assert [c.text for c in naive_chunks(text, path="src/app.py", content_type="code")] == [text]


# every naive chunk points to its exact text, has no section line, and the chunks are the word windows of
# the whole text, whatever the type (each text starts with a heading, which the naive strategy ignores)
@pytest.mark.parametrize("content_type", ["prose", "tabular", "code"])
@pytest.mark.parametrize("text", [LONG, MIXED, TABLE, FUNCTIONS], ids=["long", "mixed", "table", "code"])
def test_chunk_doc_naive_points_to_the_text(text, content_type):
    text = "# Τίτλος\n\n" + text
    doc = document(text, path="a/b.txt", content_type=content_type)
    found = chunk_doc(doc, ChunkingConfig(strategy="naive", narrative_words=50))
    assert [(c.char_start, c.char_end) for c in found] == split_windows(text, 0, len(text), 50, 0.2)
    for c in found:
        assert doc.raw_text[c.char_start:c.char_end] == c.text
        assert c.text == c.text.strip() and c.text
        assert c.index_text == f"File: a/b.txt\n\n{c.text}"
    assert [c.char_start for c in found] == sorted({c.char_start for c in found})  # in order, no two the same


# fixes after the spot check of the corpus (L51-L54, D114)

# L54: a section with only its heading joins the deeper section right after it (D104 changed)
JOIN_CASES = {
    "a heading followed by a deeper one": ("# Α\n## Β\nβ", [("# Α\n## Β\nβ", "Α > Β")]),
    "a chain of headings": ("# Α\n## Β\n### Γ\nγ", [("# Α\n## Β\n### Γ\nγ", "Α > Β > Γ")]),
    "empty lines between them": ("# Α\n\n## Β\n\nβ", [("# Α\n\n## Β\n\nβ", "Α > Β")]),
    "joined, then back up": ("# Α\n## Β\nβ\n## Γ\nγ", [("# Α\n## Β\nβ", "Α > Β"), ("## Γ\nγ", "Α > Γ")]),
    "the same level stays apart": ("# Α\n# Β\nβ", [("# Α", "Α"), ("# Β\nβ", "Β")]),
    "a higher level stays apart": ("## Α\n# Β\nβ", [("## Α", "Α"), ("# Β\nβ", "Β")]),
    "the last heading stays alone": ("# Α\nα\n## Β", [("# Α\nα", "Α"), ("## Β", "Α > Β")]),
    "text before the first heading is not a heading": ("Πρόλογος\n## Β\nβ", [("Πρόλογος", ""), ("## Β\nβ", "Β")]),
    "a heading with code under it is not alone": (
        f"# Α\n{FENCE}\nx\n{FENCE}\n## Β\nβ", [(f"# Α\n{FENCE}\nx\n{FENCE}", "Α"), ("## Β\nβ", "Α > Β")]),
    "a heading inside code does not join": (
        f"# Α\n{FENCE}\n# x\n{FENCE}\nα\n## Β\nβ", [(f"# Α\n{FENCE}\n# x\n{FENCE}\nα", "Α"), ("## Β\nβ", "Α > Β")]),
}


@cases("text, expected", JOIN_CASES)
def test_split_sections_joins_a_lone_heading(text, expected):
    assert sections(text) == expected


@pytest.mark.parametrize("text", [text for text, _ in JOIN_CASES.values()])
def test_split_sections_joined_covers_the_text(text):
    test_split_sections_covers_the_text(text)


# L51: only the formats whose parser writes headings are cut at headings; in plain text "# " is a comment,
# and plain text is cut into blocks of whole lines (windows only inside a line longer than the limit)
def plain_chunks(text, path="notes/todo.txt", words=400, overlap=0.2):
    return chunk_doc(document(text, path=path), ChunkingConfig(narrative_words=words, overlap=overlap))


# (text, path, words, [text of each chunk])
PLAIN_CASES = {
    "a comment in a config file is not a heading": (
        "# Doxyfile\nPROJECT = x\n\n# the name\nNAME = y", "conf/Doxyfile.in", 400, ["# Doxyfile\nPROJECT = x\n\n# the name\nNAME = y"]),
    "a hash line in a txt is not a heading": ("# Τίτλος\nκείμενο", "notes/todo.txt", 400, ["# Τίτλος\nκείμενο"]),
    "a file without an extension": ("# build\nall: main\n\tcc main.c", "src/Makefile", 400, ["# build\nall: main\n\tcc main.c"]),
    "paragraphs are kept whole": ("α β γ\n\nδ ε ζ\n\nη θ", "notes/todo.txt", 6, ["α β γ\n\nδ ε ζ", "η θ"]),
    "rows of data are never cut": ("1 2 3\n4 5 6\n7 8 9", "data/u.data", 4, ["1 2 3", "4 5 6", "7 8 9"]),
    "a line longer than the limit is cut into windows": (
        "α\n\n" + numbered(10) + "\n\nβ", "notes/todo.txt", 4, ["α", "w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9", "β"]),
}


@cases("text, path, words, expected", PLAIN_CASES)
def test_chunk_doc_plain_text(text, path, words, expected):
    assert [(c.text, c.index_text) for c in plain_chunks(text, path, words)] == [
        (piece, header("", path) + piece) for piece in expected]


# the windows inside a long line take the overlap of the config
def test_chunk_doc_plain_text_uses_the_overlap():
    assert [c.text for c in plain_chunks(numbered(10), words=4, overlap=0.5)] == [
        "w0 w1 w2 w3", "w2 w3 w4 w5", "w4 w5 w6 w7", "w6 w7 w8 w9"]


# these formats get their headings from the parser (D29), also with a capital extension
@pytest.mark.parametrize("ext", [".md", ".markdown", ".pdf", ".docx", ".pptx", ".odt", ".rtf", ".html", ".epub", ".ipynb",
                                 ".xlsx", ".ods", ".MD"])
def test_chunk_doc_headings_of_parsed_formats(ext):
    found = chunks_of(document("# Α\nα\n# Β\nβ", path=f"a/b{ext}"))
    assert [c.index_text.split("\n")[1] for c in found] == ["Section: Α", "Section: Β"]


# plain text, unknown extensions and pictures (OCR) have no headings
@pytest.mark.parametrize("ext", [".txt", ".in", "", ".yaml", ".tex", ".ini", ".dat", ".png", ".properties"])
def test_chunk_doc_no_headings_in_plain_text(ext):
    found = chunks_of(document("# Α\nα\n# Β\nβ", path=f"a/b{ext}"))
    assert [c.text for c in found] == ["# Α\nα\n# Β\nβ"]
    assert all("Section:" not in c.index_text for c in found)


# plain text keeps every word, points to its exact text, and no chunk is over the limit
@pytest.mark.parametrize("words", [400, 50, 7])
@pytest.mark.parametrize("text", [LONG, MIXED, FUNCTIONS, numbered(401)], ids=["long", "mixed", "code", "one long line"])
def test_chunk_doc_plain_text_keeps_every_word(text, words):
    doc = document(text, path="notes/todo.txt")
    found = chunk_doc(doc, ChunkingConfig(narrative_words=words))
    covered = [False] * len(text)
    for c in found:
        assert doc.raw_text[c.char_start:c.char_end] == c.text and c.text == c.text.strip()
        assert len(c.text.split()) <= words
        covered[c.char_start:c.char_end] = [True] * (c.char_end - c.char_start)
    assert all(covered[m.start()] for m in re.finditer(r"\S+", text))
    assert [c.char_start for c in found] == sorted({c.char_start for c in found})


# ---------- tables ----------

def table_chunks(text, rows=20, words=400, path="data/grades.csv"):
    doc = document(text, path=path, content_type="tabular")
    return chunk_doc(doc, ChunkingConfig(narrative_words=words, tabular_rows=rows))


SHEETS = ("# Sheet: Έξοδα\n" + "\n".join(f"Μήνας: {m}; Ποσό: {m * 10}" for m in range(1, 25))
          + "\n\n# Sheet: Έσοδα\nΜήνας: 1; Ποσό: 900")


# a tabular document goes to row groups, one sheet never shares a chunk with another
def test_chunk_doc_cuts_tables_into_rows():
    found = table_chunks(SHEETS, path="data/budget.xlsx")
    assert [(c.text.count("\n") + 1, c.text.split("\n")[0], c.index_text.split("\n")[1]) for c in found] == [
        (20, "# Sheet: Έξοδα", "Section: Sheet: Έξοδα"),
        (5, "Μήνας: 20; Ποσό: 200", "Section: Sheet: Έξοδα"),
        (2, "# Sheet: Έσοδα", "Section: Sheet: Έσοδα")]
    assert all(c.content_type == "tabular" and c.chunk_strategy == "content_aware" for c in found)


# the limits come from the config: tabular_rows and narrative_words
def test_chunk_doc_uses_the_row_settings():
    csv = "\n".join(f"a: {i}; b: {i}" for i in range(10))
    assert [c.text.count("\n") + 1 for c in table_chunks(csv, rows=4)] == [4, 4, 2]
    assert [c.text.count("\n") + 1 for c in table_chunks(csv, words=8)] == [2, 2, 2, 2, 2]


# a csv has no sheet heading, so its chunks have no section line, and rows are not cut into windows
def test_chunk_doc_csv_without_heading():
    csv = "\n".join(f"Όνομα: φοιτητής{i}; Βαθμός: {i}" for i in range(3))
    assert [c.index_text for c in table_chunks(csv, words=8)] == [
        "File: data/grades.csv\n\nΌνομα: φοιτητής0; Βαθμός: 0\nΌνομα: φοιτητής1; Βαθμός: 1",
        "File: data/grades.csv\n\nΌνομα: φοιτητής2; Βαθμός: 2"]


# prose is still cut into word windows with overlap (already true, so not xfail)
def test_chunk_doc_prose_is_not_cut_into_rows():
    text = "\n".join(f"γραμμή {i}" for i in range(30))
    assert len(chunks_of(document(text))) == 1


# a csv has no headings either: a row that starts with "# " stays a row
def test_chunk_doc_csv_has_no_headings():
    found = table_chunks("# Σημείωση\nΌνομα: α\nΌνομα: β", rows=2)
    assert [c.text for c in found] == ["# Σημείωση\nΌνομα: α", "Όνομα: β"]
    assert all("Section:" not in c.index_text for c in found)


# ---------- code ----------

def code_chunks(text, path, words=400):
    return chunk_doc(document(text, path=path, content_type="code"), ChunkingConfig(narrative_words=words))


# a code file gets the names of its functions in the section, and is never cut at "headings"
def test_chunk_doc_code_with_a_grammar():
    text = "# Τίτλος που δεν είναι επικεφαλίδα\nimport os\n\ndef f():\n    return 1\n\ndef g():\n    return 2"
    assert [c.index_text for c in code_chunks(text, "src/app.py")] == [f"File: src/app.py\nSection: f, g\n\n{text}"]


# the word limit of code comes from the config
def test_chunk_doc_code_uses_the_config():
    text = "def f():\n    a = 1\n    b = 2\n\ndef g():\n    c = 3"
    assert [c.index_text.split("\n")[1] for c in code_chunks(text, "src/app.py", words=10)] == ["Section: f", "Section: g"]


# .h files are read as C++: the class gets its name
def test_chunk_doc_header_file_is_cpp():
    text = "class Reader {\npublic:\n    int read() { return 1; }\n};"
    assert [c.index_text.split("\n")[1] for c in code_chunks(text, "include/reader.h")] == ["Section: Reader"]


# code without a grammar goes to blocks between empty lines, without a section
def test_chunk_doc_code_without_a_grammar():
    text = "# a\nx 1\n\n# b\ny 2"
    assert [(c.text, c.index_text) for c in code_chunks(text, "data/run.alpha", words=4)] == [
        ("# a\nx 1", "File: data/run.alpha\n\n# a\nx 1"), ("# b\ny 2", "File: data/run.alpha\n\n# b\ny 2")]


# a grammar that cannot be loaded is like no grammar: the file still gets chunks
def test_chunk_doc_code_when_the_grammar_fails(monkeypatch):
    monkeypatch.setattr(code_splitter, "code_parser", lambda language: None)
    text = "def f():\n    return 1"
    assert [c.index_text for c in code_chunks(text, "src/app.py")] == [f"File: src/app.py\n\n{text}"]


# the grammars folder is part of the chunking config
def test_chunking_config_has_the_grammars_folder():
    assert ChunkingConfig().grammars == "data/grammars"


# --- the table of the chunk lengths that alfa chunk prints (D113) ---

def chunks_with(*texts):
    return [make_chunk(document(text), 0, len(text), "", "content_aware") for text in texts]


def of_words(*counts):
    return chunks_with(*(" ".join(["w"] * n) for n in counts))  # n words are 2n - 1 characters


# the example of the explanation: mean 319, median 385 (between the 5th and the 6th), p90 400
def test_length_stats():
    stats = length_stats(of_words(50, 120, 300, 350, 380, 390, 400, 400, 400, 400))
    assert stats == {"chunks": 10, "empty": 0,
                     "chars": {"mean": 637, "median": 769, "p90": 799},
                     "words": {"mean": 319, "median": 385, "p90": 400}}


# p90 is the length of a real chunk: the smallest one with at least 90% of the chunks at or below it
@pytest.mark.parametrize("counts, p90", [
    ([5], 5),
    (range(1, 11), 9),
    (range(1, 12), 10),
    (range(1, 21), 18),
    (range(1, 26), 23),
    (range(1, 31), 27),
    ([3, 1, 2], 3),
    ([400] * 9 + [1], 400),
], ids=["one chunk", "10 chunks", "11 chunks: 9.9 goes up", "20 chunks", "25 chunks: 22.5 goes up",
        "30 chunks: a real chunk, not between two", "not in order", "small last"])
def test_length_stats_p90(counts, p90):
    assert length_stats(of_words(*counts))["words"]["p90"] == p90


# the median of an odd count is the middle chunk; the mean is not rounded
def test_length_stats_median_and_mean():
    words = length_stats(of_words(1, 10, 2))["words"]
    assert words["median"] == 2
    assert words["mean"] == pytest.approx(13 / 3)
    assert length_stats(of_words(1, 2))["words"]["median"] == pytest.approx(1.5)


# chunks of documents without text are counted, but they do not pull the lengths down
def test_length_stats_without_text():
    found = of_words(10, 20) + chunks_with("")
    assert length_stats(found) == {"chunks": 3, "empty": 1,
                                   "chars": {"mean": 29, "median": 29, "p90": 39},
                                   "words": {"mean": 15, "median": 15, "p90": 20}}
    zero = {"mean": 0, "median": 0, "p90": 0}
    assert length_stats(chunks_with("", "")) == {"chunks": 2, "empty": 2, "chars": zero, "words": zero}
    assert length_stats([]) == {"chunks": 0, "empty": 0, "chars": zero, "words": zero}


# words are counted as everywhere in the chunker: anything between spaces, tabs or new lines
def test_length_stats_counts_words_and_characters():
    stats = length_stats(chunks_with("α\tβ\n\nγ,δ  ε"))
    assert (stats["words"]["mean"], stats["chars"]["mean"]) == (4, 11)
