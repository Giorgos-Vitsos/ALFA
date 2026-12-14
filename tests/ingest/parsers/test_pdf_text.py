# pdf whose text comes out broken: old greek fonts, cut words, rubbish under a scan
import subprocess
import sys

import pymupdf
import pytest

from helpers.cases import cases
from helpers.parsing import parse_one
from helpers.pdf import (
    CELL_H, CELL_W, FOUND, GRADES_TEXT, LANDSCAPE, LOGO, PORTRAIT, SCAN, draw_table, grid, pdf_bytes, read,
    scan_pdf, tables_pdf, toc_pdf,
)
from rag_fs.ingest.parsers.pdf import read_pdf


# greek text as an old pdf font gives it: the windows-1253 bytes read as latin-1 ("και" -> "êáé")
def old_greek(text):
    return text.encode("cp1253").decode("latin-1")


# (html of one page, text)
OLD_GREEK_CASES = {
    "greek words": (f"<p>{old_greek('Υπολογίστε το ολοκλήρωμα της συνάρτησης.')}</p>",
                    "Υπολογίστε το ολοκλήρωμα της συνάρτησης."),
    "english words and numbers stay": (f"<p>{old_greek('Η γλώσσα Java είναι στην ενότητα 3.5 (σημείωση).')}</p>",
                                       "Η γλώσσα Java είναι στην ενότητα 3.5 (σημείωση)."),
    "capitals with accent": (f"<p>{old_greek('Άσκηση 2: Ένα πρόγραμμα. Ήταν ίδιο όταν Όλγα, Ύλη, Ώρα.')}</p>",
                             "Άσκηση 2: Ένα πρόγραμμα. Ήταν ίδιο όταν Όλγα, Ύλη, Ώρα."),
    "paragraphs of the page": (f"<p>{old_greek('Πρώτη παράγραφος.')}</p><p>{old_greek('Δεύτερη παράγραφος.')}</p>",
                               "Πρώτη παράγραφος.\n\nΔεύτερη παράγραφος."),
    "a letter that windows-1253 does not have stays": (f"<p>{old_greek('Το γράμμα')} Ò {old_greek('μένει όπως είναι.')}</p>",
                                                       "Το γράμμα Ò μένει όπως είναι."),
    "a letter that only iso-8859-7 has": (f"<p>{old_greek('Το σημάδι')} ª {old_greek('είναι υπογεγραμμένη.')}</p>",
                                          "Το σημάδι ͺ είναι υπογεγραμμένη."),
    "greek page with many english words": (
        f"<p>{old_greek('Η εντολή System.out.println του Java τυπώνει text στο console window.')}</p>",
        "Η εντολή System.out.println του Java τυπώνει text στο console window."),
}


@cases("html, expected", OLD_GREEK_CASES)
def test_read_pdf_fixes_old_greek(tmp_path, html, expected):
    assert read(tmp_path, [html]) == expected


# (html of one page) text with letters from the top half of latin-1 that is not old greek
NOT_OLD_GREEK = {
    "french and german words in english": "<p>The café in München serves crème brûlée and good coffee every day.</p>",
    "greek that is already right": "<p>Το κείμενο είναι ήδη σωστό, με τόνους και διαλυτικά: ϊ, ΐ.</p>",
    "one odd word in a long page": "<p>Ten words of plain english text and then one odd ÉÈÊ.</p>",
    "a sign alone": "<p>The price is 5 £ or 6 € and the temperature 20 °C.</p>",
    "words with half their letters accented": "<p>Déjà vu, déjà fait, déjà dit: le café est très bon.</p>",
    "a fifth of the words is not enough": "<p>Il a été vu hier.</p>",
    "fractions in a recipe": "<p>Add ¼ cup of milk, ¾ cup of flour, ¼ cup of sugar and ¾ cup of water.</p>",
}


@cases("html", NOT_OLD_GREEK)
def test_read_pdf_keeps_latin_letters(tmp_path, html):
    assert read(tmp_path, [html]) == pdf_text_of(html)


# the text of the html when it goes through the pdf with no change
def pdf_text_of(html):
    return html.removeprefix("<p>").removesuffix("</p>")


# each page is checked on its own: an old greek page is fixed, a french page next to it is not
def test_read_pdf_fixes_old_greek_page_by_page(tmp_path):
    pages = [f"<p>{old_greek('Η πρώτη σελίδα είναι ελληνικά.')}</p>", "<p>La deuxième page est très française.</p>"]
    assert read(tmp_path, pages) == "Η πρώτη σελίδα είναι ελληνικά.\n\nLa deuxième page est très française."


# a table on an old greek page is fixed too
def test_read_pdf_fixes_old_greek_in_tables(tmp_path):
    table = grid([[old_greek("Όνομα"), old_greek("Βαθμός")], [old_greek("Μαρία"), "9"], [old_greek("Νίκος"), "7"]])
    text = tables_pdf(tmp_path, [[(150, f"<p>{old_greek('Οι βαθμοί του μαθήματος.')}</p>"), (250, table)]])
    assert text == "Οι βαθμοί του μαθήματος.\n\n" + GRADES_TEXT


# a page that is only a table of old greek is fixed
def test_read_pdf_fixes_a_page_that_is_only_an_old_greek_table(tmp_path):
    table = grid([[old_greek("Όνομα"), old_greek("Βαθμός")], [old_greek("Μαρία"), "9"], [old_greek("Νίκος"), "7"]])
    assert tables_pdf(tmp_path, [[(250, table)]]) == GRADES_TEXT


# a line as a font without a table of characters gives it: control characters among capitals and numbers
BROKEN_LINE = "\x00\x00K\x00L\x04\x1b 3.\x00\x00 M(\x08)N, \x00\x00 12 \x00P\x00."

# a line of a LaTeX pdf: a few control characters for the big brackets of a formula
LATEX_LINE = "f(x) = \x10 x + 1 \x11 for x > 0 and \x10 x - 1 \x11 for x < 0, so f is not continuous at 0."


# a pdf whose pages hold html, lines written straight with a font (so control characters stay in the text)
# and tables whose cells are written straight with a font
def font_pdf(tmp_path, pages):
    doc = pymupdf.open()
    for html, lines, cells in pages:
        page = doc.new_page()
        if html:
            page.insert_htmlbox(pymupdf.Rect(50, 50, 500, 300), html)
        for n, line in enumerate(lines):
            page.insert_text((50, 350 + 20 * n), line, fontname="helv")
        if cells:
            draw_table(page, 500, grid([[""] * len(cells[0])] * len(cells)))
            for r, row in enumerate(cells):
                for c, cell in enumerate(row):
                    page.insert_text((53 + c * CELL_W, 500 + r * CELL_H + 15), cell, fontname="helv")
    f = tmp_path / "font.pdf"
    doc.save(f)
    return read_pdf(f)


# a page of text from a broken font goes to OCR, though it has no image and many characters
def test_read_pdf_page_with_a_broken_font_goes_to_ocr(tmp_path, ocr_answer):
    assert font_pdf(tmp_path, [("", [BROKEN_LINE] * 4, None)]) == (FOUND[0], True)
    assert len(ocr_answer["calls"]) == 1


# only the broken page is read, between pages with good text
def test_read_pdf_only_the_broken_page_goes_to_ocr(tmp_path, ocr_answer):
    pages = [("<p>Πρώτη σελίδα.</p>", [], None), ("", [BROKEN_LINE] * 4, None), ("<p>Τρίτη σελίδα.</p>", [], None)]
    assert font_pdf(tmp_path, pages) == ("Πρώτη σελίδα.\n\n" + FOUND[0] + "\n\nΤρίτη σελίδα.", True)
    assert len(ocr_answer["calls"]) == 1


# a broken font in the cells of a table counts too
def test_read_pdf_table_with_a_broken_font_goes_to_ocr(tmp_path, ocr_answer):
    cells = [["\x00K\x00\x04", "\x00\x1b1\x00"], ["\x00M\x08\x00", "\x002\x00\x00"], ["\x00N\x00\x04", "\x003\x08\x00"]]
    text, used = font_pdf(tmp_path, [("", [], cells)])
    assert used is True and len(ocr_answer["calls"]) == 1


# a broken font that puts spaces between its letters: the spaces do not hide how much of the text is broken
def test_read_pdf_broken_font_with_spaces_goes_to_ocr(tmp_path, ocr_answer):
    assert font_pdf(tmp_path, [("", ["\x00 a b c " * 10] * 2, None)]) == (FOUND[0], True)


# when OCR cannot read the broken page either, its text stays as it was
def test_read_pdf_broken_page_keeps_its_text_when_ocr_fails(tmp_path, ocr_answer):
    ocr_answer["answer"] = ("χ;ζ", 20.0)
    text, used = font_pdf(tmp_path, [("", [BROKEN_LINE] * 4, None)])
    assert used is False and "M(" in text


# (html, lines written with a font) pages that keep their text and do not go to OCR
NOT_BROKEN = {
    "latex formulas with a few control characters": ("", [LATEX_LINE] * 3),
    "a column of numbers, one per line": ("<p>" + "<br>".join(str(n) for n in range(1, 41)) + "</p>", []),
    "a line of a broken font in a long page": (
        "<p>" + "Κείμενο της σελίδας με αρκετές σωστές λέξεις για να μετράει. " * 6 + "</p>", [BROKEN_LINE]),
}


@cases("html, lines", NOT_BROKEN)
def test_read_pdf_page_that_is_not_broken_stays(tmp_path, ocr_answer, html, lines):
    text, used = font_pdf(tmp_path, [(html, lines, None)])
    assert used is False and ocr_answer["calls"] == []


# (pages, page size, text)
BROKEN_ACROSS_CASES = {
    "word broken between two pages": (
        ["<p>Η πρώτη πρόταση. Η πληρο-</p>", "<p>φορία συνεχίζει. Και άλλη.</p>"], PORTRAIT,
        "Η πρώτη πρόταση. Η πληροφορία συνεχίζει. Και άλλη."),
    "word broken between two blocks of a page": (
        ["<p>Η πληρο-</p><p>φορία της σελίδας.</p>"], PORTRAIT, "Η πληροφορία της σελίδας."),
    "hyphen word used elsewhere keeps its hyphen": (
        ["<p>Ένα well-known θέμα, ένα well-</p>", "<p>known άλλο.</p>"], PORTRAIT,
        "Ένα well-known θέμα, ένα well-known άλλο."),
    "next page after the next one": (
        ["<p>Η πληρο-</p>", "<p>φορία δύο.</p>", "<p>Τρίτη σελίδα.</p>"], PORTRAIT,
        "Η πληροφορία δύο.\n\nΤρίτη σελίδα."),
}


@cases("pages, size, expected", BROKEN_ACROSS_CASES)
def test_read_pdf_joins_a_word_broken_across_blocks(tmp_path, pages, size, expected):
    assert read(tmp_path, pages, size) == expected


# (pages, page size, text) blocks that stay apart
NOT_BROKEN_ACROSS = {
    "capital on the next page": (["<p>Το τέλος με παύλα-</p>", "<p>Κεφάλαιο 3</p>"], PORTRAIT,
                                 "Το τέλος με παύλα-\n\nΚεφάλαιο 3"),
    "number on the next page": (["<p>Το μάθημα ΗΥ-</p>", "<p>340 είναι εδώ.</p>"], PORTRAIT,
                                "Το μάθημα ΗΥ-\n\n340 είναι εδώ."),
    "a dash with a space before it": (["<p>Η τιμή είναι -</p>", "<p>πέντε βαθμοί.</p>"], PORTRAIT,
                                      "Η τιμή είναι -\n\nπέντε βαθμοί."),
    "slides are not joined": (["<p>Η πληρο-</p>", "<p>φορία</p>"], LANDSCAPE,
                              "# Slide 1\n\nΗ πληρο-\n\n# Slide 2\n\nφορία"),
}


@cases("pages, size, expected", NOT_BROKEN_ACROSS)
def test_read_pdf_keeps_blocks_apart(tmp_path, pages, size, expected):
    assert read(tmp_path, pages, size) == expected


# a table after a broken word is not joined to it, even when its first cell starts with a small letter
def test_read_pdf_does_not_join_a_word_to_a_table(tmp_path):
    table = grid([["όνομα", "βαθμός"], ["Μαρία", "9"]])
    text = tables_pdf(tmp_path, [[(150, "<p>Οι βαθμοί του μαθή-</p>")], [(250, table)]])
    assert text == "Οι βαθμοί του μαθή-\n\nόνομα: Μαρία; βαθμός: 9"


# a table that ends in a hyphen is not joined to the text after it
def test_read_pdf_does_not_join_a_table_to_the_next_text(tmp_path):
    table = grid([["Μάθημα", "Σχόλιο"], ["ΗΥ-340", "καλό-"]])
    text = tables_pdf(tmp_path, [[(150, table), (300, "<p>τατο μάθημα.</p>")]])
    assert text == "Μάθημα: ΗΥ-340; Σχόλιο: καλό-\n\nτατο μάθημα."


# a word broken before a table is joined to the text after the table, not to the table
def test_read_pdf_word_broken_around_a_table_is_left(tmp_path):
    table = grid([["Όνομα", "Βαθμός"], ["Μαρία", "9"]])
    text = tables_pdf(tmp_path, [[(150, "<p>Η πληρο-</p>"), (250, table), (400, "<p>φορία μετά.</p>")]])
    assert text == "Η πληρο-\n\nΌνομα: Μαρία; Βαθμός: 9\n\nφορία μετά."


# (html of one page, text)
CAPITALS_HYPHEN_CASES = {
    "latin acronym": ("<p>Τα PDF-<br>αρχεία ανοίγουν.</p>", "Τα PDF-αρχεία ανοίγουν."),
    "greek acronym": ("<p>Τα ΑΕΙ-<br>ιδρύματα της χώρας.</p>", "Τα ΑΕΙ-ιδρύματα της χώρας."),
    "acronym with a number": ("<p>Ένα MP3-<br>αρχείο ήχου.</p>", "Ένα MP3-αρχείο ήχου."),
    "one capital letter": ("<p>Οι Χ-<br>ακτίνες περνούν.</p>", "Οι Χ-ακτίνες περνούν."),
    "a word all in capitals is joined": ("<p>Η ΠΛΗΡΟ-<br>ΦΟΡΙΑ ΤΟΥ ΤΙΤΛΟΥ</p>", "Η ΠΛΗΡΟΦΟΡΙΑ ΤΟΥ ΤΙΤΛΟΥ"),
}


@cases("html, expected", CAPITALS_HYPHEN_CASES)
def test_read_pdf_keeps_the_hyphen_after_capitals(tmp_path, html, expected):
    assert read(tmp_path, [html]) == expected


# a word that only starts with a capital is joined as before
@pytest.mark.parametrize("html, expected", [
    ("<p>Η Πληρο-<br>φορία αρχίζει.</p>", "Η Πληροφορία αρχίζει."),
    ("<p>Το Java-<br>script τρέχει.</p>", "Το Javascript τρέχει."),
])
def test_read_pdf_joins_a_word_that_starts_with_a_capital(tmp_path, html, expected):
    assert read(tmp_path, [html]) == expected


# two words in capitals with a hyphen, written so elsewhere in the document, keep it
def test_read_pdf_keeps_a_hyphen_between_capitals_used_elsewhere(tmp_path):
    html = "<p>Τα ΑΕΙ-ΤΕΙ και τα ΑΕΙ-<br>ΤΕΙ της χώρας.</p>"
    assert read(tmp_path, [html]) == "Τα ΑΕΙ-ΤΕΙ και τα ΑΕΙ-ΤΕΙ της χώρας."


# an acronym at the end of a page keeps its hyphen with the next page
def test_read_pdf_keeps_the_hyphen_after_capitals_across_pages(tmp_path):
    assert read(tmp_path, ["<p>Τα PDF-</p>", "<p>αρχεία ανοίγουν.</p>"]) == "Τα PDF-αρχεία ανοίγουν."


# latin letters that the OCR read instead of greek are fixed only on the scanned pages: a page with real text keeps
# what was written, but its greek words help to fix the scanned page
def test_parse_file_fixes_lookalikes_only_on_scanned_pages(tmp_path, ocr_answer):
    ocr_answer["answer"] = ("Η άσκηση KAI η εργασία παραδίδονται μαζί.", 95.0)
    scan_pdf(tmp_path, [[(0.2, 0.3, "<p>Η εργασία KAI η άσκηση και οι λύσεις.</p>")], [(0.2, 0.5, SCAN)]])
    doc = parse_one(tmp_path, "mixed.pdf", (tmp_path / "scan.pdf").read_bytes())
    assert (doc.parse_status, doc.raw_text) == (
        "ocr", "Η εργασία KAI η άσκηση και οι λύσεις.\n\nΗ άσκηση ΚΑΙ η εργασία παραδίδονται μαζί.")


# a word broken from a page with text into a scanned page is one word, and the OCR part of it is fixed
def test_parse_file_fixes_lookalikes_of_a_word_broken_into_a_scanned_page(tmp_path, ocr_answer):
    ocr_answer["answer"] = ("ματισμού KAI η λύση της εργασίας.", 95.0)
    scan_pdf(tmp_path, [[(0.2, 0.3, "<p>Η εργασία και η άσκηση του προγραμ-</p>")], [(0.2, 0.5, SCAN)]])
    doc = parse_one(tmp_path, "mixed.pdf", (tmp_path / "scan.pdf").read_bytes())
    assert doc.raw_text == "Η εργασία και η άσκηση του προγραμματισμού ΚΑΙ η λύση της εργασίας."


# the pdf reader prints nothing of its own (D99): no advice to install packages, no messages of the C library.
# In the corpus scan they were hundreds of lines, and the advice went to stdout, where the summary goes
def test_read_pdf_prints_nothing(tmp_path):
    good = tmp_path / "good.pdf"
    good.write_bytes(pdf_bytes(["<p>Κείμενο της σελίδας.</p>"]))
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 3 0 R>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n")
    code = ("import sys\nfrom pathlib import Path\nfrom rag_fs.config import OCRConfig\n"
            "from rag_fs.ingest.parsers.pdf import read_pdf\n"
            "for name in sys.argv[1:]:\n"
            "    try:\n        read_pdf(Path(name), OCRConfig())\n"
            "    except Exception:\n        pass\n")
    run = subprocess.run([sys.executable, "-c", code, str(good), str(broken)], capture_output=True, text=True)
    assert (run.stdout, run.stderr) == ("", "")


# the messages of the C library about broken pdfs are not shown (D99): in the corpus scan one broken pdf gave
# ~80 lines. A pdf that makes them could not be built for a test, so the test asks pymupdf for its setting
def test_mupdf_errors_are_not_shown():
    import rag_fs.ingest.parsers.pdf  # noqa: F401 (the setting is made when the reader is imported)
    assert pymupdf.TOOLS.mupdf_display_errors() is False


# a page with a little real text (a closing slide) keeps it: the OCR replaces the text of a page only when it
# reads clearly more (twice as much), like a scan with a short watermark (D100)
def test_read_pdf_keeps_short_text_when_ocr_reads_no_more(tmp_path, ocr_answer):
    ocr_answer["answer"] = ("[hank youl", 95.0)
    text, used = scan_pdf(tmp_path, [[(0.2, 0.3, "<p>Thank you!</p>"), (0.4, 0.6, LOGO)]])
    assert (text, used) == ("Thank you!", False)


# and the OCR still wins when it reads much more than the page had
def test_read_pdf_ocr_wins_when_it_reads_more(tmp_path, ocr_answer):
    ocr_answer["answer"] = ("Η σελίδα που σκαναρίστηκε έχει πολύ περισσότερο κείμενο από το μικρό σημείωμα.", 95.0)
    text, used = scan_pdf(tmp_path, [[(0.05, 0.1, "<p>Σημείωμα</p>"), (0.2, 0.6, SCAN)]])
    assert used and "πολύ περισσότερο κείμενο" in text


# a bookmark that is not found on its page goes after the heading of the bookmark before it on the same page,
# at the end of the page, so the headings keep the order of the bookmarks (D100)
def test_bookmark_not_found_after_a_found_one_keeps_the_order(tmp_path):
    pages = ["<p>Επισκόπηση</p><p>Κείμενο της ενότητας.</p>"]
    toc = [[1, "Επισκόπηση", 1], [2, "Λεπτομέρειες που δεν φαίνονται", 1]]
    assert toc_pdf(tmp_path, pages, toc) == "# Επισκόπηση\n\nΚείμενο της ενότητας.\n\n## Λεπτομέρειες που δεν φαίνονται"


# (L55) a scanner can put a broken text layer over the picture of a page; that page goes to OCR too,
# and the OCR text is kept only when it has more words than the layer
JUNK = "<p>" + "7« /f a ^ fCA ?OiC 4^ — ± (: . " * 4 + "</p>"


def words_and_numbers(words, numbers):
    return "<p>" + " ".join(["λέξεις"] * words + ["123"] * numbers) + "</p>"


JUNK_CASES = {
    "broken layer and a picture: OCR": ([[(0.1, 0.3, JUNK), (0.4, 0.7, SCAN)]], FOUND, (FOUND[0], True)),
    "the OCR reads even fewer words: the layer stays": (
        [[(0.1, 0.3, JUNK), (0.4, 0.7, SCAN)]], ("^^ ~~ 7 4 | (( )) ^^ ~~ 7 4 | ((", 95.0), (None, False)),
    "broken layer without a picture: no OCR": ([[(0.1, 0.3, JUNK)]], FOUND, (None, False)),
    "29 words in a hundred and a picture: OCR": (
        [[(0.1, 0.4, words_and_numbers(29, 71)), (0.5, 0.7, SCAN)]], FOUND, (FOUND[0], True)),
    "30 words in a hundred and a picture: no OCR": (
        [[(0.1, 0.4, words_and_numbers(30, 70)), (0.5, 0.7, SCAN)]], FOUND, (None, False)),
    "19 tokens are too few to judge": ([[(0.1, 0.3, words_and_numbers(0, 19)), (0.5, 0.7, SCAN)]], FOUND, (None, False)),
    "20 tokens are enough": ([[(0.1, 0.3, words_and_numbers(0, 20)), (0.5, 0.7, SCAN)]], FOUND, (FOUND[0], True)),
}


@cases("pages, found, expected", JUNK_CASES)
def test_read_pdf_broken_text_layer(tmp_path, ocr_answer, pages, found, expected):
    ocr_answer["answer"] = found
    text, used = scan_pdf(tmp_path, pages)
    if expected[0] is None:  # the page keeps its own text
        assert not used and text and FOUND[0] not in text
    else:
        assert (text, used) == expected


# L58: an address cut at the end of a line is joined without a space; anything else is joined with a space
URL_CASES = {
    "cut after a dot": ("<p>Στη σελίδα https://elearn.<br>uoc.gr. Τέλος.</p>", "Στη σελίδα https://elearn.uoc.gr. Τέλος."),
    "cut after the colon": ("<p>Στη σελίδα https:<br>//elearn.uoc.gr τέλος.</p>", "Στη σελίδα https://elearn.uoc.gr τέλος."),
    "www and a path": ("<p>Δες το www.csd.<br>uoc.gr/~hy252 εδώ.</p>", "Δες το www.csd.uoc.gr/~hy252 εδώ."),
    "a sentence after an address": ("<p>Δες το https://a.com.<br>Μετά συνεχίζουμε.</p>", "Δες το https://a.com. Μετά συνεχίζουμε."),
    "an address that ends with a letter": ("<p>Δες https://site.gr<br>e.g. το παράδειγμα.</p>", "Δες https://site.gr e.g. το παράδειγμα."),
    "a word that is not an address": ("<p>Τέλος της πρότασης.<br>uoc.gr είναι εδώ.</p>", "Τέλος της πρότασης. uoc.gr είναι εδώ."),
}


@cases("html, expected", URL_CASES)
def test_read_pdf_joins_a_cut_address(tmp_path, html, expected):
    assert read(tmp_path, [html]) == expected
