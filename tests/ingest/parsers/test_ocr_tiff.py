# tiffs of many scanned pages: headers, and words cut between pages
from helpers.cases import cases
from helpers.ocr import SENTENCE, picture
from helpers.parsing import parse_picture
from rag_fs.ingest.parsers import ocr as ocr_module
from rag_fs.ingest.parsers.pages import join_broken_pages

BOOK = "Αλγόριθμοι και Δομές Δεδομένων"
PAGES = ["Το πρώτο κεφάλαιο ξεκινάει εδώ.", "Η δεύτερη σελίδα συνεχίζει το θέμα.", "Η τρίτη σελίδα έχει ένα παράδειγμα."]


# a scanned tiff of three pages, with the text the OCR gives for each page in order
def scanned_tiff(tmp_path, monkeypatch, texts):
    answers = [(text, 95.0) for text in texts]
    monkeypatch.setattr(ocr_module, "ocr_image", lambda image, ocr: answers.pop(0))
    first = picture(SENTENCE)
    return parse_picture(tmp_path, "book.tif", first, save_all=True, append_images=[first] * (len(texts) - 1)).raw_text


# headers and page numbers repeated on the pages of a scanned tiff are removed, like in a scanned pdf
def test_parse_file_drops_headers_of_a_scanned_tiff(tmp_path, monkeypatch):
    texts = [f"{BOOK}\n\n{page}\n\n{n}" for n, page in enumerate(PAGES, 1)]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == f"{BOOK}\n\n" + "\n\n".join(PAGES)


# a tiff of only two pages keeps everything
def test_parse_file_two_page_tiff_keeps_its_lines(tmp_path, monkeypatch):
    texts = [f"{BOOK}\n\n{page}" for page in PAGES[:2]]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == "\n\n".join(texts)


# a blank page of the book has only its header and number: it leaves no empty paragraph behind
def test_parse_file_tiff_page_of_only_a_header(tmp_path, monkeypatch):
    texts = [f"{BOOK}\n\n{PAGES[0]}\n\n1", f"{BOOK}\n\n2", f"{BOOK}\n\n{PAGES[2]}\n\n3"]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == f"{BOOK}\n\n{PAGES[0]}\n\n{PAGES[2]}"


# two title lines of a scanned tiff come back in their order, at the top
def test_parse_file_tiff_with_two_title_lines(tmp_path, monkeypatch):
    uni, dept = "Πανεπιστήμιο Κρήτης", "Τμήμα Επιστήμης Υπολογιστών"
    texts = [f"{uni}\n\n{dept}\n\n{page}" for page in PAGES]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == f"{uni}\n\n{dept}\n\n" + "\n\n".join(PAGES)


# a word with a hyphen on one page of a tiff keeps its hyphen when it is cut on another page
def test_parse_file_tiff_knows_the_words_of_every_page(tmp_path, monkeypatch):
    texts = ["Το e-mail της σχολής.", "Στείλτε το e-\nmail σας."]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == "Το e-mail της σχολής.\n\nΣτείλτε το e-mail σας."


# a title of two lines that repeats on every page comes back once, as one line
def test_parse_file_tiff_title_of_two_lines(tmp_path, monkeypatch):
    texts = [f"Πανεπιστήμιο\nΚρήτης\n\n{page}" for page in PAGES]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == "Πανεπιστήμιο Κρήτης\n\n" + "\n\n".join(PAGES)


# (text of each page of a scanned tiff, text that comes out)
TIFF_BROKEN_ACROSS = {
    "word broken between two pages": (
        ["Η πρώτη πρόταση. Η πληρο-", "φορία συνεχίζει. Και άλλη."], "Η πρώτη πρόταση. Η πληροφορία συνεχίζει. Και άλλη."),
    "word broken between two paragraphs of a page": (["Η πληρο-\n\nφορία της σελίδας."], "Η πληροφορία της σελίδας."),
}


@cases("texts, expected", TIFF_BROKEN_ACROSS)
def test_parse_file_tiff_joins_a_word_broken_across_pages(tmp_path, monkeypatch, texts, expected):
    assert scanned_tiff(tmp_path, monkeypatch, texts) == expected


# an empty paragraph from the OCR leaves no gap
def test_parse_file_tiff_empty_paragraph_leaves_no_gap(tmp_path, monkeypatch):
    texts = ["Η πρώτη παράγραφος εδώ.\n\n\n\nΗ δεύτερη παράγραφος εδώ."]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == "Η πρώτη παράγραφος εδώ.\n\nΗ δεύτερη παράγραφος εδώ."


# a capital at the start of the next page is not joined
def test_parse_file_tiff_keeps_pages_apart_before_a_capital(tmp_path, monkeypatch):
    texts = ["Το τέλος της σελίδας με παύλα-", "Κεφάλαιο τρία της ενότητας"]
    assert scanned_tiff(tmp_path, monkeypatch, texts) == "Το τέλος της σελίδας με παύλα-\n\nΚεφάλαιο τρία της ενότητας"


# (text before, text after, words of the document, joined text or None)
JOIN_PAGES_CASES = {
    "broken word": ("Η πληρο-", "φορία συνεχίζει.", set(), "Η πληροφορία συνεχίζει."),
    "hyphen word used elsewhere": ("Ένα well-", "known θέμα.", {"well-known"}, "Ένα well-known θέμα."),
    "capital after": ("Το τέλος-", "Κεφάλαιο τρία.", set(), None),
    "number after": ("Το μάθημα ΗΥ-", "340 εδώ.", set(), None),
    "space before the hyphen": ("Η τιμή είναι -", "πέντε.", set(), None),
    "hyphen not at the end": ("Ένα well-known θέμα.", "και άλλο.", set(), None),
    "a sign before the next word": ("Η πληρο-", "(φορία) εδώ.", set(), None),
    "empty text before": ("", "φορία.", set(), None),
    "empty text after": ("Η πληρο-", "", set(), None),
}


@cases("before, after, words, expected", JOIN_PAGES_CASES)
def test_join_broken_pages(before, after, words, expected):
    assert join_broken_pages(before, after, words) == expected
