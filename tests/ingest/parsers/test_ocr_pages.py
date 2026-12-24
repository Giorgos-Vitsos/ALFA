# scans of many pages: a long one is first tried on a sample of 10, and when none of them gives text the rest are not read
# the same for the pages of a pdf and of a tiff
import pytest

from helpers.cases import cases
from helpers.ocr import grey_page, page_text, picture, SENTENCE
from helpers.parsing import parse_picture
from helpers.pdf import LONG_TEXT, scan_pdf
from rag_fs.config import OCRConfig
from rag_fs.ingest.parsers import ocr as ocr_module
from rag_fs.ingest.parsers.ocr import ocr_sample, read_image
from rag_fs.ingest.parsers.pages import join_broken_pages


TITLE = "Αλγόριθμοι και Δομές Δεδομένων"


# --- which pages are in the sample ---

# 30 pages to read: the sample is 10 of them spread from start to end, the rest are the other 20 in order
def test_sample_of_many_pages():
    assert ocr_sample(list(range(30))) == ([0, 3, 6, 9, 12, 15, 18, 21, 24, 27], [i for i in range(30) if i % 3])


# the sample is of page numbers and not of places in the list
def test_sample_gives_page_numbers():
    candidates = [4, 9, 11, 12, 15, 20, 21, 22, 30, 31, 33, 40]
    sample, rest = ocr_sample(candidates)
    assert len(sample) == 10 and len(set(sample)) == 10 and set(sample) <= set(candidates)
    assert sample[0] == 4 and sorted(sample + rest) == candidates and not set(sample) & set(rest)


# 10 pages or fewer: every page is in the sample, once, and nothing is left
@pytest.mark.parametrize("count", [0, 1, 4, 9, 10])
def test_sample_of_few_pages(count):
    assert ocr_sample(list(range(5, 5 + count))) == (list(range(5, 5 + count)), [])


# 11 pages: 10 different pages in the sample, the one left in the rest
def test_sample_of_eleven_pages():
    sample, rest = ocr_sample(list(range(11)))
    assert len(set(sample)) == 10 and len(rest) == 1 and sorted(sample + rest) == list(range(11))


# --- reading with the sample ---

# a pdf of scanned pages; the pages in "skipped" have typed text, so they need no OCR
def grey_pdf(tmp_path, count, skipped):
    return scan_pdf(tmp_path, [[(0.1, 0.3, LONG_TEXT)] if i in skipped else [(0.1, 0.9, grey_page(i))] for i in range(count)])


# a tiff of scanned pages; the pages in "skipped" are too small to read
def grey_tiff(tmp_path, count, skipped):
    frames = [grey_page(i, (100, 100) if i in skipped else (400, 400)) for i in range(count)]
    frames[0].save(tmp_path / "book.tif", save_all=True, append_images=frames[1:], compression="tiff_lzw")
    return read_image(tmp_path / "book.tif", OCRConfig())


# reads a scan of so many pages, gives (text, if OCR was used)
@pytest.fixture(params=[grey_pdf, grey_tiff], ids=["pdf", "tiff"])
def read_scan(request, tmp_path):
    return lambda count, skipped=(): request.param(tmp_path, count, skipped)


# no page of the sample gives text: only the 10 pages of the sample, spread over the scan, are read
def test_stops_when_the_sample_has_no_text(read_scan, ocr_by_page):
    assert read_scan(30) == ("", False)
    calls = ocr_by_page["calls"]
    assert len(calls) == 10 and len(set(calls)) == 10
    assert min(calls) <= 2 and max(calls) >= 27


# a book whose first 10 pages have no text (cover, blank pages) still gets all its text, in order, every page read
# once; with 11 pages, the one that is not in the sample is read too
@pytest.mark.parametrize("count, good", [(30, range(10, 30)), (11, range(11))], ids=["empty first pages", "11 pages"])
def test_reads_all_when_the_sample_has_text(read_scan, ocr_by_page, count, good):
    ocr_by_page["good"] = set(good)
    assert read_scan(count) == ("\n\n".join(page_text(i) for i in good), True)
    assert sorted(ocr_by_page["calls"]) == list(range(count))


# with 10 pages or fewer, every one is read once, in order
@pytest.mark.parametrize("count", [1, 4, 10])
def test_reads_every_page_of_a_short_scan(read_scan, ocr_by_page, count):
    assert read_scan(count) == ("", False)
    assert ocr_by_page["calls"] == list(range(count))


# pages that are not read with OCR are not in the sample
def test_sample_is_only_of_pages_for_ocr(read_scan, ocr_by_page):
    skipped = range(0, 24, 2)
    _, used = read_scan(24, skipped)
    assert used is False
    calls = ocr_by_page["calls"]
    assert len(calls) == 10 and len(set(calls)) == 10 and not set(calls) & set(skipped)


# a title on every page but the cover comes back on the first page that has it, though the sample was read first
def test_title_goes_to_its_first_page(read_scan, ocr_by_page):
    ocr_by_page["good"] = set(range(1, 30))
    ocr_by_page["title"] = f"{TITLE}\n\n"
    text, _ = read_scan(30)
    assert text.startswith(f"{TITLE}\n\n{page_text(1)}")
    assert text.count(TITLE) == 1


# ---------- tiffs of many pages: headers, and words cut between pages ----------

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
