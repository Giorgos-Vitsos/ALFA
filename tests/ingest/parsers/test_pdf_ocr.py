# pdf with scanned pages: when a page is read with OCR and what is kept
import pymupdf
import pytest

from helpers.cases import cases
from helpers.ocr import SENTENCE
from helpers.parsing import parse_one
from helpers.pdf import FOUND, LANDSCAPE, LOGO, LONG_TEXT, PORTRAIT, SCAN, grid, png, scan_pdf
from rag_fs.config import OCRConfig
from rag_fs.ingest.parsers import OCR_PARSERS, PARSERS
from rag_fs.ingest.parsers.pdf import read_pdf

WATERMARK = "<p>Σαρωμένο με την εφαρμογή ScanApp Pro, έκδοση 2.4 για Android</p>"
CLASS = grid([["Όνομα", "Βαθμός"]] + [[name, "9"] for name in ["Μαρία", "Νίκος", "Ελένη", "Γιώργος", "Δήμητρα", "Κατερίνα"]])
FOUND_PAGE = ("Το κείμενο που βρήκε το OCR σε μια σελίδα που σκαναρίστηκε ολόκληρη, με πολλές προτάσεις "
              "και αρκετές λέξεις, πολύ περισσότερες από τη σύντομη λεζάντα που είχε η σελίδα.", 95.0)
TEXT_49 = "Μια σελίδα με λίγο κείμενο και ένα λογότυπο εδώ.."
TEXT_50 = "Μια σελίδα με λίγο κείμενο και ένα λογότυπο εδώ..."
CLASS_TEXT = "\n".join(f"Όνομα: {n}; Βαθμός: 9" for n in ["Μαρία", "Νίκος", "Ελένη", "Γιώργος", "Δήμητρα", "Κατερίνα"])
FIRST_PAGE = "<p>Πρώτη σελίδα.</p>"

# (pages, size, what ocr_image gives, what read_pdf gives)
OCR_PAGE_CASES = {
    "scanned page": ([[(0.2, 0.5, SCAN)]], PORTRAIT, FOUND, (FOUND[0], True)),
    "text page is not touched": ([[(0.2, 0.3, FIRST_PAGE)]], PORTRAIT, FOUND, ("Πρώτη σελίδα.", False)),
    "scanned page after a text page": (
        [[(0.2, 0.3, FIRST_PAGE)], [(0.2, 0.5, SCAN)]], PORTRAIT, FOUND, ("Πρώτη σελίδα.\n\n" + FOUND[0], True)),
    "a page number and a scan: OCR replaces the page": (
        [[(0.05, 0.1, "<p>Σελίδα 3</p>"), (0.2, 0.5, SCAN)]], PORTRAIT, FOUND, (FOUND[0], True)),
    "scanned slide": ([[(0.2, 0.6, SCAN)]], LANDSCAPE, FOUND, ("# Slide 1\n\n" + FOUND[0], True)),
    "enough text and a logo: no OCR": ([[(0.2, 0.4, LONG_TEXT), (0.6, 0.7, LOGO)]], PORTRAIT, FOUND,
                                       ("Κείμενο της σελίδας με αρκετές λέξεις. " * 2 + "Κείμενο της σελίδας με αρκετές λέξεις.", False)),
    "little text and no picture: no OCR": (
        [[(0.2, 0.3, "<p>Μια σύντομη σελίδα χωρίς εικόνες.</p>")]], PORTRAIT, FOUND, ("Μια σύντομη σελίδα χωρίς εικόνες.", False)),
    "49 characters and a picture: OCR": ([[(0.2, 0.3, f"<p>{TEXT_49}</p>"), (0.6, 0.7, LOGO)]], PORTRAIT, FOUND_PAGE, (FOUND_PAGE[0], True)),
    "50 characters and a picture: no OCR": ([[(0.2, 0.3, f"<p>{TEXT_50}</p>"), (0.6, 0.7, LOGO)]], PORTRAIT, FOUND, (TEXT_50, False)),
    "a table counts as text: no OCR": ([[(0.1, 0.5, CLASS), (0.7, 0.8, LOGO)]], PORTRAIT, FOUND, (CLASS_TEXT, False)),
    "sure but too short: not kept": ([[(0.2, 0.5, SCAN)]], PORTRAIT, ("ΟΚ", 95.0), ("", False)),
    "long but unsure: not kept": (
        [[(0.2, 0.5, SCAN)]], PORTRAIT, ("Ένα κείμενο που μοιάζει μεγάλο αλλά είναι θόρυβος", 30.0), ("", False)),
}


# which pages go to OCR and when their text is kept, right at the limits
@cases("pages, size, found, expected", OCR_PAGE_CASES)
def test_read_pdf_ocr_of_pages(tmp_path, ocr_answer, pages, size, found, expected):
    ocr_answer["answer"] = found
    assert scan_pdf(tmp_path, pages, size) == expected


# a page drawn only with lines has no picture to read
def test_read_pdf_page_of_lines_only(tmp_path, ocr_answer):
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(100, 100, 300, 300), color=(0, 0, 0))
    f = tmp_path / "lines.pdf"
    doc.save(f)
    assert read_pdf(f) == ("", False)


# a long watermark on every scanned page is a header: once it is removed the page is empty and is read by OCR
def test_read_pdf_scans_with_a_watermark(tmp_path, ocr_answer):
    ocr_answer["answer"] = [(f"Σελίδα {word} του σκαναρίσματος.", 95.0) for word in ["πρώτη", "δεύτερη", "τρίτη"]]
    text, used = scan_pdf(tmp_path, [[(0.02, 0.07, WATERMARK), (0.2, 0.5, SCAN)]] * 3)
    assert used and text.count("του σκαναρίσματος") == 3


# the bookmark title is found in the text that OCR gave
def test_read_pdf_bookmark_in_a_scanned_page(tmp_path, ocr_answer):
    body = "Το εργαστήριο της Python είναι την Τρίτη."
    ocr_answer["answer"] = (f"Εισαγωγή\n\n{body}", 95.0)
    assert scan_pdf(tmp_path, [[(0.2, 0.5, SCAN)]], toc=[[1, "Εισαγωγή", 1]]) == (f"# Εισαγωγή\n\n{body}", True)


# the OCR settings are used: they reach the OCR, and the page picture has the dpi of the config
def test_read_pdf_uses_the_ocr_config(tmp_path, ocr_answer):
    settings = OCRConfig(languages=["eng"], dpi=30)
    scan_pdf(tmp_path, [[(0.2, 0.5, SCAN)]], ocr=settings)
    [(image, ocr)] = ocr_answer["calls"]
    assert ocr is settings and image.width == round(PORTRAIT[0] * 30 / 72)


# a scanned pdf through parse_file and the real OCR: the whole page is read, page number too, with the status ocr
def test_parse_file_scanned_pdf(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_htmlbox(pymupdf.Rect(50, 40, 545, 85), "<p>Σελίδα 3</p>")
    page.insert_image(pymupdf.Rect(50, 170, 545, 420), stream=png(SCAN))
    scanned = parse_one(tmp_path, "scan.pdf", doc.tobytes())
    assert (scanned.parse_status, scanned.raw_text) == ("ocr", "Σελίδα 3\n\n" + SENTENCE)


# .pdf and the xps formats that pymupdf also opens go through the OCR readers
@pytest.mark.parametrize("ext", [".pdf", ".xps", ".oxps"])
def test_pdf_is_an_ocr_reader(ext):
    assert OCR_PARSERS[ext] is read_pdf and ext not in PARSERS


BODIES = ["Το πρώτο κεφάλαιο ξεκινάει εδώ.", "Η δεύτερη σελίδα συνεχίζει το θέμα.", "Η τρίτη σελίδα έχει ένα παράδειγμα.",
          "Η τέταρτη σελίδα κλείνει το κεφάλαιο."]
UNI = "Πανεπιστήμιο Κρήτης"
DEPT = "Τμήμα Επιστήμης Υπολογιστών"
NOTE = "Σημείωση για όλες τις ασκήσεις"

# pages of five paragraphs, each paragraph different on every page
LONG = [f"Α {w}.\n\nΒ {w}.\n\nΓ {w}.\n\nΔ {w}.\n\nΕ {w}." for w in ["άλφα", "βήτα", "γάμμα", "δέλτα"]]
MIDDLE = [f"Αρχή {w}\n\nΣυνέχεια {w}\n\n{NOTE}\n\nΠαράδειγμα {w}\n\nΤέλος {w}" for w in ["άλφα", "βήτα", "γάμμα", "δέλτα"]]


# a scanned pdf of one picture per page; the fake OCR gives the text of each page, in order
def scanned_book(tmp_path, ocr_answer, pages, text_pages=()):
    ocr_answer["answer"] = [(text, 95.0) for i, text in enumerate(pages) if i not in text_pages]
    layout = [[(0.2, 0.5, f"<p>{pages[i]}</p>")] if i in text_pages else [(0.2, 0.5, SCAN)] for i in range(len(pages))]
    return scan_pdf(tmp_path, layout)[0]


# (text of each scanned page, text after read_pdf)
OCR_HEADER_CASES = {
    "book title on top": (
        [f"Αλγόριθμοι και Δομές Δεδομένων\n\n{b}" for b in BODIES], "Αλγόριθμοι και Δομές Δεδομένων\n\n" + "\n\n".join(BODIES)),
    "page number at the bottom": ([f"{b}\n\n{n}" for n, b in enumerate(BODIES, 12)], "\n\n".join(BODIES)),
    "header and page number with words": pytest.param(
        [f"ΚΕΦΑΛΑΙΟ 2\n\n{b}\n\nΣελίδα {n}" for n, b in enumerate(BODIES, 1)], "ΚΕΦΑΛΑΙΟ 2\n\n" + "\n\n".join(BODIES)),
    "two header lines": pytest.param(
        [f"{UNI}\n\n{DEPT}\n\n{b}" for b in BODIES], f"{UNI}\n\n{DEPT}\n\n" + "\n\n".join(BODIES)),
    "watermark at the bottom comes back once, at the top": (
        [f"{b}\n\nΣαρώθηκε με την εφαρμογή ScanApp" for b in BODIES], "Σαρώθηκε με την εφαρμογή ScanApp\n\n" + "\n\n".join(BODIES)),
    "two header lines above a long page": pytest.param(
        [f"{UNI}\n\n{DEPT}\n\n{b}" for b in LONG], f"{UNI}\n\n{DEPT}\n\n" + "\n\n".join(LONG)),
    "two footer lines below a long page": (
        [f"{b}\n\n{UNI}\n\n{DEPT}" for b in LONG], f"{UNI}\n\n{DEPT}\n\n" + "\n\n".join(LONG)),
    "the header is also in the middle of a page: that one stays": (
        [f"{DEPT}\n\n{b}".replace("Β ", f"{DEPT}\n\nΒ ") for b in LONG],
        f"{DEPT}\n\n" + "\n\n".join(b.replace("Β ", f"{DEPT}\n\nΒ ") for b in LONG)),
    "a blank page with only the header loses it": (
        [f"{DEPT}\n\n{b}" for b in BODIES[:3]] + [DEPT], f"{DEPT}\n\n" + "\n\n".join(BODIES[:3])),
    "header on half of the pages": (
        [f"Αλγόριθμοι και Δομές Δεδομένων\n\n{b}" if i % 2 else b for i, b in enumerate(BODIES)],
        f"{BODIES[0]}\n\nΑλγόριθμοι και Δομές Δεδομένων\n\n" + "\n\n".join(BODIES[1:])),
}


# lines that repeat at the top or the bottom of the scanned pages are headers and footers, as in pages with text
@cases("pages, expected", OCR_HEADER_CASES)
def test_read_pdf_drops_headers_of_scanned_pages(tmp_path, ocr_answer, pages, expected):
    assert scanned_book(tmp_path, ocr_answer, pages) == expected


# (text of each scanned page, text after read_pdf) where nothing may be removed
OCR_KEPT_CASES = {
    "repeated in the middle of the page stays": (MIDDLE, "\n\n".join(MIDDLE)),
    "on fewer than half of the pages it stays": (
        [f"Αλγόριθμοι και Δομές Δεδομένων\n\n{b}" if i == 0 else b for i, b in enumerate(BODIES)],
        "Αλγόριθμοι και Δομές Δεδομένων\n\n" + "\n\n".join(BODIES)),
    "copies of the same one paragraph page stay": (["Αίτηση εγγραφής στο εργαστήριο"] * 3, "\n\n".join(["Αίτηση εγγραφής στο εργαστήριο"] * 3)),
    "a line twice on one page counts once": (
        [f"Αλγόριθμοι και Δομές Δεδομένων\n\n{b}\n\nΑλγόριθμοι και Δομές Δεδομένων" if i == 0 else b for i, b in enumerate(BODIES)],
        "Αλγόριθμοι και Δομές Δεδομένων\n\n" + BODIES[0] + "\n\nΑλγόριθμοι και Δομές Δεδομένων\n\n" + "\n\n".join(BODIES[1:])),
    "one paragraph pages do not count": (
        [DEPT] * 3 + [f"{DEPT}\n\n{b}" for b in BODIES[:2]], "\n\n".join([DEPT] * 3 + [f"{DEPT}\n\n{b}" for b in BODIES[:2]])),
    "only two scanned pages: nothing is removed": (
        [f"Αλγόριθμοι και Δομές Δεδομένων\n\n{b}" for b in BODIES[:2]],
        "\n\n".join(f"Αλγόριθμοι και Δομές Δεδομένων\n\n{b}" for b in BODIES[:2])),
}


# a line repeated in the middle of the page, on too few pages, or in a pdf with too few scanned pages is not a header
@cases("pages, expected", OCR_KEPT_CASES)
def test_read_pdf_keeps_lines_that_are_not_headers(tmp_path, ocr_answer, pages, expected):
    assert scanned_book(tmp_path, ocr_answer, pages) == expected


# only the scanned pages are counted: a text page with the same line keeps it
def test_read_pdf_ocr_headers_only_on_scanned_pages(tmp_path, ocr_answer):
    title = "Αλγόριθμοι και Δομές Δεδομένων"
    pages = [f"{title}. Πρόλογος του βιβλίου."] + [f"{title}\n\n{b}" for b in BODIES[1:]]
    text = scanned_book(tmp_path, ocr_answer, pages, text_pages={0})
    assert text == f"{title}. Πρόλογος του βιβλίου.\n\n{title}\n\n" + "\n\n".join(BODIES[1:])


# the watermark text of the pages comes back once and does not stop the OCR of the first page
def test_read_pdf_watermark_comes_back_once(tmp_path, ocr_answer):
    ocr_answer["answer"] = [(f"Σελίδα {word} του σκαναρίσματος.", 95.0) for word in ["πρώτη", "δεύτερη", "τρίτη"]]
    text, used = scan_pdf(tmp_path, [[(0.02, 0.07, WATERMARK), (0.2, 0.5, SCAN)]] * 3)
    assert used and text.count("του σκαναρίσματος") == 3 and text.count("ScanApp") == 1


# a title found both in the text of the pages and in the text of OCR comes back only once
def test_read_pdf_title_from_text_and_ocr_comes_back_once(tmp_path, ocr_answer):
    mark = "Σαρωμένο με την εφαρμογή ScanApp Pro, έκδοση 2.4 για Android"
    ocr_answer["answer"] = [(f"{mark}\n\n{b}", 95.0) for b in BODIES[:3]]
    text, _ = scan_pdf(tmp_path, [[(0.02, 0.07, WATERMARK), (0.2, 0.5, SCAN)]] * 3)
    assert text == f"{mark}\n\n" + "\n\n".join(BODIES[:3])


# the same title on scanned pages first and on text pages later comes back once, on the earliest page
def test_read_pdf_title_comes_back_on_its_earliest_page(tmp_path, ocr_answer):
    title = "Αλγόριθμοι και Δομές Δεδομένων"
    ocr_answer["answer"] = [(f"{title}\n\n{b}", 95.0) for b in BODIES[:3]]
    scanned = [[(0.2, 0.5, SCAN)]] * 3
    typed = [[(0.03, 0.08, f"<p>{title}</p>"), (0.3, 0.4, f"<p>{word}</p>")] for word in ["Δ", "Ε", "Ζ"]]
    text, _ = scan_pdf(tmp_path, scanned + typed)
    assert text == f"{title}\n\n" + "\n\n".join(BODIES[:3] + ["Δ", "Ε", "Ζ"])
