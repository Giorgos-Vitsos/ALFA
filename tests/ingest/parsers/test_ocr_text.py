# the cleaning of the text that comes from OCR: latin letters that look greek, cut lines and words
import pytest

from helpers.cases import cases
from helpers.ocr import SENTENCE, picture
from helpers.parsing import parse_one, parse_picture
from helpers.pdf import SCAN, scan_pdf
from rag_fs.config import CorpusConfig
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.parsers import ocr as ocr_module, parse_file


# (what the OCR read, text after parse_file)
LOOKALIKE_CASES = {
    "latin capital inside a greek word": ("Η προθεσμία είναι 12 Mαρτίου και ισχύει.", "Η προθεσμία είναι 12 Μαρτίου και ισχύει."),
    "latin lower letter inside a greek word": ("Το μάθημα έχει εργαστήριo κάθε εβδομάδα.", "Το μάθημα έχει εργαστήριο κάθε εβδομάδα."),
    "whole word in latin that the text has in greek": (
        "Η εργασία KAI η άσκηση παραδίδονται και οι δύο.", "Η εργασία ΚΑΙ η άσκηση παραδίδονται και οι δύο."),
    "article in latin": ("H εργασία παραδίδεται και η άσκηση επίσης.", "Η εργασία παραδίδεται και η άσκηση επίσης."),
    "lower case word in latin": ("Η άσκηση και o φοιτητής, ο καθηγητής και ο βοηθός.",
                                 "Η άσκηση και ο φοιτητής, ο καθηγητής και ο βοηθός."),
    "greek word only with a capital in the text": ("Η εργασία KAI η άσκηση. Και οι δύο μαζί.", "Η εργασία ΚΑΙ η άσκηση. Και οι δύο μαζί."),
    "polytonic word": ("Tὸ βιβλίον τῆς βιβλιοθήκης.", "Τό βιβλίον τής βιβλιοθήκης."),  # and monotonic after (D100)
    "ordinal with digits": ("Το 1oς όροφος της σχολής.", "Το 1ος όροφος της σχολής."),
}

# (what the OCR read) where nothing may change
LOOKALIKE_KEPT = {
    "acronym that is not a greek word": "Η διεύθυνση IP του υπολογιστή και η πύλη.",
    "acronym with other latin letters": "Το πρωτόκολλο TCP και το UDP της εργασίας.",
    "english text": "The TOP five items of the list are here.",
    "word with digits": "Το μόριο H2O και το νερό της άσκησης.",
    "latin word with other latin letters inside greek text": "Η εργασία σε Java και η άσκηση σε Python.",
}


# OCR text through parse_file, with the fake OCR answer
def parse_ocr_text(tmp_path, monkeypatch, text):
    monkeypatch.setattr(ocr_module, "ocr_image", lambda image, ocr: (text, 95.0))
    return parse_picture(tmp_path, "page.png", picture(SENTENCE))


# Latin letters that look Greek are turned Greek, inside Greek words or when the Greek word is in the text
@cases("read, expected", LOOKALIKE_CASES)
def test_parse_file_fixes_latin_lookalikes_of_ocr(tmp_path, monkeypatch, read, expected):
    assert parse_ocr_text(tmp_path, monkeypatch, read).raw_text == expected


# Latin words that are not Greek words stay as they are
@cases("read", LOOKALIKE_KEPT)
def test_parse_file_keeps_latin_words_of_ocr(tmp_path, monkeypatch, read):
    assert parse_ocr_text(tmp_path, monkeypatch, read).raw_text == read


# a text file is not OCR, so its Latin letters are left as they were written
def test_parse_file_does_not_fix_lookalikes_outside_ocr(tmp_path):
    text = "Η εργασία KAI η άσκηση παραδίδονται και οι δύο."
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "notes.txt").write_text(text, encoding="utf-8")
    assert parse_file(scan(CorpusConfig(roots=[root])).files[0]).raw_text == text


# (what the OCR read, text after parse_file)
CLEAN_CASES = {
    "lines of a paragraph": ("Πρώτη σειρά της παραγράφου\nκαι δεύτερη σειρά.", "Πρώτη σειρά της παραγράφου και δεύτερη σειρά."),
    "spaces inside a line": ("Η εργασία   του μαθήματος.", "Η εργασία του μαθήματος."),
    "word cut at the end of a line": ("Η εργασία παραδί-\nδεται αύριο.", "Η εργασία παραδίδεται αύριο."),
    "word with a hyphen in the text": ("Στείλτε το e-\nmail σας. Το e-mail είναι υποχρεωτικό.",
                                       "Στείλτε το e-mail σας. Το e-mail είναι υποχρεωτικό."),
    "second part with a capital": ("Το λεξικό είναι Ελληνο-\nΑγγλικό.", "Το λεξικό είναι Ελληνο-Αγγλικό."),
}


# the lines of a paragraph join, and words cut at the end of a line join like in a pdf
@cases("read, expected", CLEAN_CASES)
def test_parse_file_cleans_the_text_of_a_picture(tmp_path, monkeypatch, read, expected):
    assert parse_ocr_text(tmp_path, monkeypatch, read).raw_text == expected


# paragraphs stay apart
def test_parse_file_keeps_the_paragraphs_of_a_picture(tmp_path, monkeypatch):
    read = "Η πρώτη παράγραφος της σελίδας.\n\nΗ δεύτερη παράγραφος της σελίδας."
    assert parse_ocr_text(tmp_path, monkeypatch, read).raw_text == read


# lookalikes (D100): a Latin word is made Greek only when the text writes it in Greek at least as often as in Latin.
# A course code in Latin on every page ("HY150") and once in Greek stays Latin where the OCR read it
def test_lookalikes_keep_a_word_the_text_writes_in_latin(tmp_path):
    pages = [[(0.2, 0.3, "<p>Course HY150 Programming. HY150 Lecture 1.</p>")],
             [(0.2, 0.3, "<p>Το μάθημα ΗΥ150 του προγράμματος. HY150 Lecture 2.</p>")],
             [(0.2, 0.5, SCAN)]]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ocr_module, "ocr_image", lambda image, ocr: ("Thank you HY 150 Programming.", 95.0))
        scan_pdf(tmp_path, pages)
        doc = parse_one(tmp_path, "slides.pdf", (tmp_path / "scan.pdf").read_bytes())
    assert doc.raw_text.endswith("Thank you HY 150 Programming.")


# (L56) a whole word in Latin capitals becomes Greek when the text has it in Greek with accents
def test_parse_file_fixes_lookalikes_without_accents(tmp_path, monkeypatch):
    read = "ENNOIA, ΣΚΟΠΟΣ ΚΑΙ ΠΕΡΙΕΧΟΜΕΝΑ. Η έννοια του σχεδίου."
    assert parse_ocr_text(tmp_path, monkeypatch, read).raw_text == "ΕΝΝΟΙΑ, ΣΚΟΠΟΣ ΚΑΙ ΠΕΡΙΕΧΟΜΕΝΑ. Η έννοια του σχεδίου."
