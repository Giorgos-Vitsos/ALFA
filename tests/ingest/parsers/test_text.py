# plain text: encodings, and the cleaning that every text gets (unicode, mojibake, polytonic)
import docx
import pytest
from odf.opendocument import OpenDocumentText

from helpers.cases import cases
from helpers.opendocument import heading as odt_heading, para
from helpers.parsing import built, parse_one
from rag_fs.ingest.chunker import split_sections
from rag_fs.ingest.parsers.text import field_address, heading, heading_level, image_note, read_text, slide_heading, word_share


NBSP = chr(0xa0)
FI = chr(0xfb01)


# one read_text case: the text written in the given encoding
# mostly english with one greek sentence: the english must not make it look like broken utf-8
ENGLISH_THEN_GREEK = ("Please send the report about the exams to the secretary before Friday so that everyone has time "
                      "to read it carefully and prepare questions for the meeting next week. ") * 3 + \
    "Θέμα: η εξεταστική του Ιουνίου στο αμφιθέατρο Α."


def encoded(text, encoding, marks=()):
    return pytest.param(text.encode(encoding), text, marks=marks, id=f"{encoding}: {text[:25]}")


# greek text with english terms and the opposite
MIXED_GREEK_ENGLISH = [
    "The retrieval step uses BM25 and dense embeddings. "
    "In the thesis we call it ανάκτηση πληροφορίας (information retrieval).",
    "Η ανάκτηση γίνεται με BM25 και dense embeddings, και μετά re-ranking με cross-encoder.",
]


# read_text finds the right encoding
@pytest.mark.parametrize("data, expected", [
    encoded("Λογαριασμός ρεύματος Μαρτίου: 54€", "utf-8"),
    encoded("Ο λογαριασμός του ρεύματος για τον Μάρτιο ήταν 54 ευρώ.", "cp1253"),
    encoded("Λογαριασμός ρεύματος", "cp1253"),
    encoded("Σημειώσεις", "cp1253"),
    encoded("Café crème, déjà vu à Paris.", "cp1252"),
    encoded("Γεια σου κόσμε", "utf-16"),
    encoded("Ναι", "cp1253", marks=pytest.mark.xfail(strict=True, reason="L28: too short to detect cp1253")),
    encoded("Όχι", "cp1253"),
    encoded("Άρτα", "cp1253"),
    encoded("Χανιά", "cp1253"),
    encoded("Ηράκλειο", "cp1253"),
    encoded("Άνοιξη στην Ήπειρο, Ώρα για Ύδρα.", "iso8859_7"),
    *[encoded(text, enc) for text in MIXED_GREEK_ENGLISH for enc in ("utf-8", "cp1253", "iso8859_7")],
    encoded("Πήγα στην Άρτα και μετά στην Αθήνα με τα παιδιά μου.", "iso8859_7"),
    encoded("Παράγραφος ¶ 3 του κανονισμού σπουδών.", "cp1253"),
    pytest.param("¶Ενότητα 3".encode(), "¶Ενότητα 3", id="utf-8 with a pilcrow before greek"),
    pytest.param("αβγδεζηθικ".encode() + b"\x93", "αβγδεζηθικ\u201c", id="utf-8 with one windows quote in ten greek letters"),  # D100
    pytest.param(b"Hello \x93world\x94", "Hello \u201cworld\u201d", id="english with windows quotes"),
    pytest.param(ENGLISH_THEN_GREEK.encode("cp1253"), ENGLISH_THEN_GREEK, id="cp1253: long english, one greek sentence"),
    pytest.param("\ufeffαβγδεζηθικ".encode() + b"\x93", "αβγδεζηθικ\u201c", id="BOM and one windows quote"),  # D100
    # a few Windows-1252 bytes inside a UTF-8 file (text pasted from Word): quotes and dashes are read as they were
    # meant, not as replacement characters. Bytes that could be Greek or Latin letters stay unknown
    pytest.param("Σημειώσεις για την εξέταση. ".encode() + b"top can\x92t point" + " και τα θέματα.".encode(),
                 "Σημειώσεις για την εξέταση. top can\u2019t point και τα θέματα.", id="utf-8 with a windows apostrophe"),
    pytest.param("Η άσκηση ".encode() + b"\x93quote\x94 \x96 dash" + " και οι λύσεις του μαθήματος.".encode(),
                 "Η άσκηση \u201cquote\u201d \u2013 dash και οι λύσεις του μαθήματος.", id="utf-8 with windows quotes and dash"),
    pytest.param("Η άσκηση και οι λύσεις του μαθήματος ".encode() + b"\xe1" + " εδώ.".encode(),
                 "Η άσκηση και οι λύσεις του μαθήματος \ufffd εδώ.", id="utf-8 with a letter byte: it stays unknown"),
    pytest.param("\ufeffΓεια σου".encode("utf-8"), "Γεια σου", id="BOM removed"),
    pytest.param(b"", "", id="empty file"),
    pytest.param(b"a\r\nb", "a\r\nb", id="line endings kept (parse_file normalizes them)"),
])
def test_read_text(tmp_path, data, expected):
    f = tmp_path / "file.txt"
    f.write_bytes(data)

    assert read_text(f) == expected


# a NUL byte means binary, also when the file is utf-8 with a few broken bytes
def test_read_text_nul_byte_in_utf8_with_a_broken_byte(tmp_path):
    f = tmp_path / "data.bin"
    f.write_bytes("Γεια σου κόσμε ".encode() * 5 + b"\x00\x93")

    with pytest.raises(ValueError):
        read_text(f)


# a few windows bytes in a utf-8 file should not lose the greek
def test_read_text_utf8_with_stray_windows_quotes_keeps_the_greek(tmp_path):
    f = tmp_path / "mixed.txt"
    f.write_bytes("Σημειώσεις για την εξεταστική ".encode() + b"\x93quote\x94"
                  + " και τα θέματα του Ιουνίου.".encode())

    text = read_text(f)

    assert "Σημειώσεις για την εξεταστική" in text
    assert "θέματα του Ιουνίου" in text


# binary data is not accepted as text
@pytest.mark.parametrize("data", [bytes(range(256)) * 4, b"ELF\x00\x00\x01abc"])
def test_read_text_rejects_binary(tmp_path, data):
    f = tmp_path / "file.bin"
    f.write_bytes(data)

    with pytest.raises(ValueError):
        read_text(f)


# (file name, text in the file, text after parse_file)
NORMALIZE_CASES = {
    "micro sign in a Greek word": ("notes.txt", "Το σήµα", "Το σήμα"),
    "math letters in Greek words": ("notes.txt", "ϕως ϐάση ϑέμα ϱοή", "φως βάση θέμα ροή"),
    "tonos before every capital vowel": (
        "notes.txt", "΄Αλφα ΄Εψιλον ΄Ητα ΄Ιωτα ΄Ομικρον ΄Υψιλον ΄Ωμέγα", "Άλφα Έψιλον Ήτα Ίωτα Όμικρον Ύψιλον Ώμέγα"),
    "acute accent before a capital": ("notes.txt", "´Ασκηση", "Άσκηση"),
    "ligature and no-break space": ("notes.txt", "ﬁle name", "file name"),
    "table cells": ("grades.csv", "Λέξη;Βαθμός\nσήµα;9\n", "Λέξη: σήμα; Βαθμός: 9"),
    "markdown heading": ("notes.md", "# ΄Ασκηση 1\n\nΤο σήµα", "# Άσκηση 1\n\nΤο σήμα"),
}


# look-alike letters and a tonos written apart become the normal Greek letters
@cases("name, written, expected", NORMALIZE_CASES)
def test_parse_file_normalizes_unicode(tmp_path, name, written, expected):
    assert parse_one(tmp_path, name, written.encode()).raw_text == expected


# text that is already right does not change
@pytest.mark.parametrize("text", ["Άσκηση και μάθημα", "Ελληνικά, English, 2024-03-01 15:30", "ΆΣΚΗΣΗ ΜΆΘΗΜΑ"])
def test_parse_file_keeps_normal_text(tmp_path, text):
    assert parse_one(tmp_path, "notes.txt", text.encode()).raw_text == text


# code is kept as written, a string in a program must not change
def test_parse_file_leaves_code_as_written(tmp_path):
    code = 'MICRO = "µ"\nPHI = "ϕ"\nTONOS = "΄Α"\nFI = "ﬁ"\n'
    assert parse_one(tmp_path, "units.py", code.encode()).raw_text == code


# utf-8 text that a program read as latin-1 and saved again ("Α" -> "Î\x91")
def as_latin1(text):
    return text.encode("utf-8").decode("latin-1")


# utf-8 text that a program read as windows-1252 ("υ" -> "Ï…"); bytes that 1252 does not have stay as latin-1
def as_cp1252(text):
    return "".join(bytes([b]).decode("cp1252", errors="ignore") or chr(b) for b in text.encode("utf-8"))


# (file name, text written in it, text that comes out)
MOJIBAKE_CASES = {
    "greek read as latin-1": ("notes.txt", as_latin1("Αποτέλεσμα εικόνας για ρομπότ"), "Αποτέλεσμα εικόνας για ρομπότ"),
    "greek read as windows-1252": ("notes.txt", as_cp1252("Το αρχείο του μαθήματος"), "Το αρχείο του μαθήματος"),
    "french read as latin-1": ("notes.txt", as_latin1("Le café est très bon"), "Le café est très bon"),
    "euro sign and quotes of three bytes": ("notes.txt", as_cp1252("Κόστος 5€ “τελικό”"), "Κόστος 5€ “τελικό”"),
    "only the broken part changes": (
        "notes.txt", "Το σωστό κείμενο και " + as_latin1("το χαλασμένο") + " μαζί.", "Το σωστό κείμενο και το χαλασμένο μαζί."),
    "fixed text is normalized after": ("notes.txt", as_latin1("Το σήµα"), "Το σήμα"),
    "table cells": ("grades.csv", "Όνομα;Σχόλιο\nΜαρία;" + as_latin1("Πολύ καλή") + "\n", "Όνομα: Μαρία; Σχόλιο: Πολύ καλή"),
    "markdown heading": ("notes.md", "# " + as_latin1("Άσκηση") + "\n\nΚείμενο", "# Άσκηση\n\nΚείμενο"),
}


@cases("name, written, expected", MOJIBAKE_CASES)
def test_parse_file_fixes_mojibake(tmp_path, name, written, expected):
    assert parse_one(tmp_path, name, written.encode()).raw_text == expected


# a word document with mojibake in a paragraph is fixed too
def test_parse_file_fixes_mojibake_in_docx(tmp_path):
    def make(f):
        d = docx.Document()
        d.add_paragraph(as_latin1("Αποτέλεσμα εικόνας"))
        d.save(f)
    assert parse_one(tmp_path, "notes.docx", built(tmp_path, "made.docx", make)).raw_text == "Αποτέλεσμα εικόνας"


# text with letters that only look like mojibake stays as it is
MOJIBAKE_KEPT = {
    "capitals with accents before ascii": "Île-de-France, São Paulo, Ãgua",
    "signs alone": "Τιμή: 5 € ή 6 £, θερμοκρασία 20 °C, © 2024",
    "letters in a row that are not utf-8": "ÀÁÂ ÃÄÅ",
    "a lead letter at the end": "Το τέλος είναι Î",
}


@cases("text", MOJIBAKE_KEPT)
def test_parse_file_keeps_text_that_is_not_mojibake(tmp_path, text):
    assert parse_one(tmp_path, "notes.txt", text.encode()).raw_text == text


# code is kept as written, even when it looks like mojibake
def test_parse_file_leaves_mojibake_in_code(tmp_path):
    code = 'BROKEN = "' + as_latin1("Α") + '"\n'
    assert parse_one(tmp_path, "broken.py", code.encode()).raw_text == code


# fixes from looking at the corpus by eye (D100, 03/11)

# the OCR of Greek writes polytonic letters (breathings, perispomeni, iota subscript): they become the monotonic
# letters people search with. Diaeresis and Latin accents stay
POLYTONIC_CASES = {
    "breathings": ("Ἑστώ ἡ μέθοδος ἐν", "Εστώ η μέθοδος εν"),
    "perispomeni and varia become tonos": ("συμμετρικῆς καλὸς", "συμμετρικής καλός"),
    "iota subscript": ("τῷ ᾳ ῃ", "τώ α η"),
    "capital with breathing and accent": ("Ἄνθρωπος Ὅμηρος", "Άνθρωπος Όμηρος"),
    "macron and breve (marks of length)": ("ᾱ ῑ ᾰ", "α ι α"),
    "diaeresis stays": ("προϊόν Ϊ ΐ", "προϊόν Ϊ ΐ"),
    "latin accents stay": ("voilà café", "voilà café"),
}


@cases("written, expected", POLYTONIC_CASES)
def test_parse_file_polytonic_to_monotonic(tmp_path, written, expected):
    assert parse_one(tmp_path, "notes.txt", written.encode()).raw_text == expected


# (L57) invisible characters are removed: zero width space, word joiner, BOM in the middle, soft hyphen;
# the zero width joiner stays (emoji and other languages need it)
def test_parse_file_drops_invisible_characters(tmp_path):
    written = "υπο\u200bδομές, λέ\u2060ξη, μέ\ufeffσα, πληρο\u00adφορία, 👩\u200d💻"
    assert parse_one(tmp_path, "notes.txt", written.encode()).raw_text == "υποδομές, λέξη, μέσα, πληροφορία, 👩\u200d💻"


# (L55) which tokens count as words: letters only, two or more, with punctuation around them
@pytest.mark.parametrize("text, expected", [
    ("λέξη, (λέξη). «word»", (3, 1.0)),
    ("α β γ x", (4, 0.0)),
    ("x2 12 — ^^ a.b", (5, 0.0)),
    ("λέξη 7", (2, 0.5)),
    ("", (0, 1.0)),
], ids=["words with punctuation", "single letters", "digits and symbols", "half", "nothing"])
def test_word_share(text, expected):
    assert word_share(text) == expected


# json is read as it is written, like code: no character is changed
def test_parse_file_json(tmp_path):
    text = '{"dependencies": {"com.unity.ugui": "1.0.0"}, "name": "' + FI + "le" + NBSP + 'x"}'
    doc = parse_one(tmp_path, "manifest.json", text.encode("utf-8"))
    assert (doc.parse_status, doc.content_type, doc.raw_text) == ("ok", "code", text)


# --- the small pieces that every office parser writes the same way: headings, pictures, links ---

# word style name to heading level (0 means not a heading)
@pytest.mark.parametrize("style, level", [
    ("Title", 1), ("Heading 1", 1), ("Heading 2", 2), ("Heading 4", 4), ("Heading 9", 9),
    ("Normal", 0), ("Caption", 0), ("Heading", 0), ("Heading Char", 0),
])
def test_heading_level(style, level):
    assert heading_level(style) == level


# (code of a field, address)
FIELD_ADDRESS_CASES = {
    "address in quotes": (' HYPERLINK "https://x.gr/guide" ', "https://x.gr/guide"),
    "address without quotes": (" HYPERLINK https://x.gr/guide ", "https://x.gr/guide"),
    "small letters": (' hyperlink "https://x.gr/guide" ', "https://x.gr/guide"),
    "tooltip before the address": (' HYPERLINK \\o "Ο οδηγός" "https://x.gr/guide" ', "https://x.gr/guide"),
    "window without quotes before the address": (" HYPERLINK \\t _blank https://x.gr/guide ", "https://x.gr/guide"),
    "switch without an argument before the address": (' HYPERLINK \\n "https://x.gr/guide" ', "https://x.gr/guide"),
    "place after the address": (' HYPERLINK "https://x.gr/guide" \\l "part2" ', "https://x.gr/guide"),
    "only a place in the file": (' HYPERLINK \\l "_Toc1" ', ""),
    "switch in capitals": (' HYPERLINK \\O "Ο οδηγός" "https://x.gr/guide" ', "https://x.gr/guide"),
    "nothing after the word": (" HYPERLINK ", ""),
    "empty quotes": (' HYPERLINK "" ', ""),
    "another field": (" PAGE ", ""),
    "a longer word": (' HYPERLINKS "https://x.gr/guide" ', ""),
    "no code": ("", ""),
}


@cases("code, expected", FIELD_ADDRESS_CASES)
def test_field_address(code, expected):
    assert field_address(code) == expected


# markdown has six levels: with more # the chunker would read a heading as text (L100)
@pytest.mark.parametrize("level, expected", [(1, "# Τίτλος"), (6, "###### Τίτλος"), (7, "###### Τίτλος"), (9, "###### Τίτλος")])
def test_heading(level, expected):
    assert heading(level, "Τίτλος") == expected


def deep_docx(path):
    document = docx.Document()
    document.add_heading("Deep", level=8)
    document.add_paragraph("Body")
    document.save(str(path))


def deep_odt(path):
    document = OpenDocumentText()
    document.text.addElement(odt_heading(8, "Deep"))
    document.text.addElement(para("Body"))
    document.save(str(path))


def deep_rtf(path):
    path.write_text(r"{\rtf1\ansi\pard\outlinelevel7 Deep\par\pard Body\par}", encoding="ascii")


@pytest.mark.parametrize("name, make", [("a.docx", deep_docx), ("a.odt", deep_odt), ("a.rtf", deep_rtf)], ids=["docx", "odt", "rtf"])
def test_a_deep_heading_is_still_a_section(tmp_path, name, make):
    make(tmp_path / name)
    doc = parse_one(tmp_path, name, (tmp_path / name).read_bytes())
    assert doc.raw_text == "###### Deep\n\nBody"
    assert [title for *_, title in split_sections(doc.raw_text)] == ["Deep"]


@pytest.mark.parametrize("number, title, expected", [(3, "Στόχοι", "# Slide 3: Στόχοι"), (3, "", "# Slide 3")])
def test_slide_heading(number, title, expected):
    assert slide_heading(number, title) == expected


def test_image_note():
    assert image_note("Χάρτης") == "[Image: Χάρτης]"
