# pdf files made by hand: typed pages, tables, bookmarks and scanned pages
import io

import pymupdf

from helpers.ocr import SENTENCE, picture
from rag_fs.ingest.parsers.pdf import read_pdf

PORTRAIT = (595, 842)
LANDSCAPE = (842, 595)


# the text of a pdf, without the flag that says if OCR was used
def pdf_text(path):
    return read_pdf(path)[0]


# a pdf with one page for each html string, as bytes
def pdf_bytes(pages, size=PORTRAIT):
    doc = pymupdf.open()
    for html in pages:
        page = doc.new_page(width=size[0], height=size[1])
        if html:
            page.insert_htmlbox(pymupdf.Rect(50, 50, 300, size[1] - 50), html)
    return doc.tobytes()


# writes the pages to a pdf file and reads it
def read(tmp_path, pages, size=PORTRAIT):
    f = tmp_path / "doc.pdf"
    f.write_bytes(pdf_bytes(pages, size))
    return pdf_text(f)


CELL_W, CELL_H = 120, 22


# draws a table with lines around every cell; cells are (row, col, rowspan, colspan, html)
def draw_table(page, y, cells):
    for r, c, rs, cs, html in cells:
        rect = pymupdf.Rect(50 + c * CELL_W, y + r * CELL_H, 50 + (c + cs) * CELL_W, y + (r + rs) * CELL_H)
        page.draw_rect(rect, color=(0, 0, 0), width=0.7)
        if html:
            page.insert_htmlbox(rect + (3, 3, -3, -3), f"<p>{html}</p>")


# a simple table from rows of html, one cell per value
def grid(rows):
    return [(r, c, 1, 1, v) for r, row in enumerate(rows) for c, v in enumerate(row)]


# a pdf whose pages hold text (y, html) and tables (y, cells), and its text
def tables_pdf(tmp_path, pages, size=PORTRAIT):
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=size[0], height=size[1])
        for y, thing in items:
            if isinstance(thing, str):
                page.insert_htmlbox(pymupdf.Rect(50, y, 500, y + 40), thing)
            else:
                draw_table(page, y, thing)
    f = tmp_path / "tables.pdf"
    doc.save(f)
    return pdf_text(f)


GRADES = grid([["Όνομα", "Βαθμός"], ["Μαρία", "9"], ["Νίκος", "7"]])
GRADES_TEXT = "Όνομα: Μαρία; Βαθμός: 9\nΌνομα: Νίκος; Βαθμός: 7"


# a pdf with one page for each html string and bookmarks [level, title, page]
def toc_pdf(tmp_path, pages, toc, size=PORTRAIT):
    doc = pymupdf.open()
    for html in pages:
        page = doc.new_page(width=size[0], height=size[1])
        if html:
            page.insert_htmlbox(pymupdf.Rect(50, 200, 400, size[1] - 150), html)
    doc.set_toc(toc)
    f = tmp_path / "toc.pdf"
    doc.save(f)
    return pdf_text(f)


SCAN = picture(SENTENCE)
LOGO = picture("Λογότυπο")
LONG_TEXT = "<p>" + "Κείμενο της σελίδας με αρκετές λέξεις. " * 3 + "</p>"


# the picture as png bytes, to place it on a pdf page
def png(image):
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


# a pdf whose pages hold, between (top, bottom) as parts of the page height, html text, tables or pictures;
# gives what read_pdf gives: (text, OCR used)
def scan_pdf(tmp_path, pages, size=PORTRAIT, toc=None, ocr=None):
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=size[0], height=size[1])
        for top, bottom, thing in items:
            rect = pymupdf.Rect(50, top * size[1], size[0] - 50, bottom * size[1])
            if isinstance(thing, str):
                page.insert_htmlbox(rect, thing)
            elif isinstance(thing, list):
                draw_table(page, rect.y0, thing)
            else:
                page.insert_image(rect, stream=png(thing))
    if toc:
        doc.set_toc(toc)
    f = tmp_path / "scan.pdf"
    doc.save(f)
    return read_pdf(f) if ocr is None else read_pdf(f, ocr)


# a fixed answer of the OCR, so that only the choices of read_pdf are tested; it keeps what it got
FOUND = ("Το κείμενο που βρήκε το OCR στη σελίδα.", 95.0)
