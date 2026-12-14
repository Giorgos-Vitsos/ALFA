# the same merged cells, line breaks and links give the same text in every format
import itertools
import zipfile

import docx
import openpyxl
import pptx
import pytest
from docx.opc.constants import RELATIONSHIP_TYPE as DOCX_RT
from docx.oxml import parse_xml
from odf.draw import Frame, Page, TextBox as OdfTextBox
from odf.opendocument import OpenDocumentPresentation, OpenDocumentSpreadsheet, OpenDocumentText
from odf.table import CoveredTableCell, Table as OdfTable, TableCell, TableRow
from odf.text import A as OdfA, P as OdfP, LineBreak as OdfLineBreak, Span as OdfSpan
from pptx.opc.constants import RELATIONSHIP_TYPE as PPTX_RT
from pptx.oxml.ns import qn as pptx_qn
from pptx.util import Inches as PptxInches

from helpers.office import LAYOUT_BLANK, R_NS, W_NS
from helpers.parsing import FIXTURES
from rag_fs.ingest.parsers import tabular
from rag_fs.ingest.parsers.office import read_docx, read_pptx
from rag_fs.ingest.parsers.opendocument import read_odf, read_ods
from rag_fs.ingest.parsers.tabular import read_xls, read_xlsx


# a writer document with one element, saved and read
def read_odt_of(element, f):
    doc = OpenDocumentText()
    doc.text.addElement(element)  # pyright: ignore[reportAttributeAccessIssue] (odfpy adds it at runtime)
    doc.save(str(f))
    return read_odf(f)


# an impress presentation of one slide with one element, saved and read
def read_odp_of(element, f):
    doc = OpenDocumentPresentation()
    frame = Frame()
    frame.addElement(element)
    page = Page(masterpagename="Default")
    page.addElement(frame)
    doc.presentation.addElement(page)  # pyright: ignore[reportAttributeAccessIssue] (odfpy adds it at runtime)
    doc.save(str(f))
    return read_odf(f).removeprefix("# Slide 1\n\n")


# every merge shape, in every format that has merged cells
# (rows as the user sees them: None = covered by a merge, merges as (top, left, bottom, right))
MERGE_SHAPES = {
    "across": (
        [("Όνομα", "Γραπτό", "Προφορικό"), ("Μαρία", "9", "8"), ("Νίκος", "απαλλαγή", None)], [(2, 1, 2, 2)],
        "Όνομα: Μαρία; Γραπτό: 9; Προφορικό: 8\nΌνομα: Νίκος; Γραπτό: απαλλαγή; Προφορικό: απαλλαγή"),
    "down": (
        [("Κατηγορία", "Μήνας", "Ποσό"), ("Ρεύμα", "Μάρτιος", "54"), (None, "Απρίλιος", "60")], [(1, 0, 2, 0)],
        "Κατηγορία: Ρεύμα; Μήνας: Μάρτιος; Ποσό: 54\nΚατηγορία: Ρεύμα; Μήνας: Απρίλιος; Ποσό: 60"),
    "down in the last column": (
        [("Όνομα", "Γραπτό", "Σχόλιο"), ("Μαρία", "9", "επανεξέταση"), ("Νίκος", "7", None)], [(1, 2, 2, 2)],
        "Όνομα: Μαρία; Γραπτό: 9; Σχόλιο: επανεξέταση\nΌνομα: Νίκος; Γραπτό: 7; Σχόλιο: επανεξέταση"),
    "2x2 block": (
        [("Όνομα", "Γραπτό", "Προφορικό"), ("Μαρία", "απαλλαγή", None), ("Νίκος", None, None)], [(1, 1, 2, 2)],
        "Όνομα: Μαρία; Γραπτό: απαλλαγή; Προφορικό: απαλλαγή\nΌνομα: Νίκος; Γραπτό: απαλλαγή; Προφορικό: απαλλαγή"),
    "empty merged area": (
        [("Όνομα", "Γραπτό", "Προφορικό"), ("Μαρία", "9", "8"), ("Νίκος", None, None)], [(2, 1, 2, 2)],
        "Όνομα: Μαρία; Γραπτό: 9; Προφορικό: 8\nΌνομα: Νίκος"),
    "title over a table of words": (
        [("Κατάλογος", None, None), ("Όνομα", "Επώνυμο", "Τμήμα"), ("Μαρία", "Παπαδάκη", "Φυσική"),
         ("Νίκος", "Λαμπράκης", "Χημεία")], [(0, 0, 0, 2)],
        "Κατάλογος\nΌνομα: Μαρία; Επώνυμο: Παπαδάκη; Τμήμα: Φυσική\nΌνομα: Νίκος; Επώνυμο: Λαμπράκης; Τμήμα: Χημεία"),
    "title over a table of numbers": (
        [("Βαθμοί", None, None), ("Όνομα", "Γραπτό", "Προφορικό"), ("Μαρία", "9", "8")], [(0, 0, 0, 2)],
        "Βαθμοί\nΌνομα: Μαρία; Γραπτό: 9; Προφορικό: 8"),
    "section row between data rows": (
        [("Όνομα", "Γραπτό", "Προφορικό"), ("Μαρία", "9", "8"), ("Επαναληπτική", None, None), ("Νίκος", "7", "6")],
        [(2, 0, 2, 2)],
        "Όνομα: Μαρία; Γραπτό: 9; Προφορικό: 8\nΕπαναληπτική\nΌνομα: Νίκος; Γραπτό: 7; Προφορικό: 6"),
}


def merged_docx(shape, f):
    rows, merges, _ = MERGE_SHAPES[shape]
    d = docx.Document()
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            t.cell(r, c).text = value or ""
    for top, left, bottom, right in merges:
        t.cell(top, left).merge(t.cell(bottom, right)).text = rows[top][left] or ""
    d.save(str(f))
    return read_docx(f)


def merged_pptx(shape, f):
    rows, merges, _ = MERGE_SHAPES[shape]
    p = pptx.Presentation()
    slide = p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK])
    t = slide.shapes.add_table(len(rows), len(rows[0]), PptxInches(1), PptxInches(1), PptxInches(6),
                               PptxInches(2)).table
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            t.cell(r, c).text = value or ""
    for top, left, bottom, right in merges:
        t.cell(top, left).merge(t.cell(bottom, right))
        t.cell(top, left).text = rows[top][left] or ""
    p.save(str(f))
    return read_pptx(f).removeprefix("# Slide 1\n\n")


def merged_xlsx(shape, f):
    rows, merges, _ = MERGE_SHAPES[shape]
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    for row in rows:
        sheet.append(row)
    for top, left, bottom, right in merges:
        sheet.merge_cells(start_row=top + 1, start_column=left + 1, end_row=bottom + 1, end_column=right + 1)
    book.save(f)
    return read_xlsx(f).removeprefix("# Sheet: Sheet\n")


# the merge shape as an odf table: the first cell of a merge says its size, the cells it hides are covered
def merged_odf_table(shape):
    rows, merges, _ = MERGE_SHAPES[shape]
    origins = {(t, l): (b - t + 1, r - l + 1) for t, l, b, r in merges}
    covered = {(r, c) for t, l, b, rr in merges for r in range(t, b + 1) for c in range(l, rr + 1)} - set(origins)
    table = OdfTable(name="Φύλλο")
    for r, row in enumerate(rows):
        tr = TableRow()
        for c, value in enumerate(row):
            if (r, c) in covered:
                tr.addElement(CoveredTableCell())
                continue
            down, across = origins.get((r, c), (1, 1))
            cell = TableCell(valuetype="string", numberrowsspanned=down, numbercolumnsspanned=across)
            if value:
                cell.addElement(OdfP(text=value))
            tr.addElement(cell)
        table.addElement(tr)
    return table


def merged_ods(shape, f):
    doc = OpenDocumentSpreadsheet()
    doc.spreadsheet.addElement(merged_odf_table(shape))  # pyright: ignore[reportAttributeAccessIssue] (odfpy adds it at runtime)
    doc.save(str(f))
    return read_ods(f).removeprefix("# Sheet: Φύλλο\n")


# the same table inside a writer document
def merged_odt(shape, f):
    return read_odt_of(merged_odf_table(shape), f)


# nothing writes xls today: one sheet per shape, made once with xlwt
def merged_xls(shape, f):
    sheets = {}
    for block in read_xls(FIXTURES / "merged.xls").split("\n\n"):
        name, text = block.removeprefix("# Sheet: ").split("\n", 1)
        sheets[name] = text
    return sheets[shape]


# the same table on a slide of an impress presentation
def merged_odp(shape, f):
    return read_odp_of(merged_odf_table(shape), f)


MERGE_FORMATS = {"docx": merged_docx, "pptx": merged_pptx, "xlsx": merged_xlsx, "xls": merged_xls, "ods": merged_ods,
                 "odt": merged_odt, "odp": merged_odp}


@pytest.mark.parametrize("fmt, shape", [pytest.param(fmt, shape, id=f"{fmt}, {shape}")
                                        for fmt, shape in itertools.product(MERGE_FORMATS, MERGE_SHAPES)])
def test_merged_cells(tmp_path, fmt, shape):
    assert MERGE_FORMATS[fmt](shape, tmp_path / f"merged.{fmt}") == MERGE_SHAPES[shape][2]


# xlsx merges from the sheet xml: tags cut between two chunks, and tags with a prefix
@pytest.mark.parametrize("chunk, prefix", [(7, ""), (1024 * 1024, "x:")], ids=["tiny chunks", "x: prefix"])
def test_read_xlsx_merges_from_the_xml(tmp_path, monkeypatch, chunk, prefix):
    merged_xlsx("across", tmp_path / "plain.xlsx")
    f = tmp_path / "merged.xlsx"
    with zipfile.ZipFile(tmp_path / "plain.xlsx") as zin, zipfile.ZipFile(f, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                ns = b'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
                data = data.replace(ns, ns + b" " + ns.replace(b"xmlns", b"xmlns:x"), 1)
                data = data.replace(b"<mergeCell ", f"<{prefix}mergeCell ".encode())
            zout.writestr(item, data)
    monkeypatch.setattr(tabular, "MB", chunk)

    assert read_xlsx(f) == "# Sheet: Sheet\n" + MERGE_SHAPES["across"][2]


# ---- line breaks inside one paragraph (D52): the same text in docx, odt, pptx and odp ----
BR = None  # a line break (shift+enter) in the parts of a paragraph


def breaks_docx(parts, f):
    d = docx.Document()
    p = d.add_paragraph()
    for part in parts:
        if part is BR:
            p.add_run().add_break()
        else:
            p.add_run(part)
    d.save(str(f))
    return read_docx(f)


def odf_paragraph(parts):
    p = OdfP()
    for part in parts:
        if part is BR:
            p.addElement(OdfLineBreak())
        else:
            p.addText(part)
    return p


def breaks_odt(parts, f):
    return read_odt_of(odf_paragraph(parts), f)


def breaks_pptx(parts, f):
    p = pptx.Presentation()
    box = p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK]).shapes.add_textbox(
        PptxInches(1), PptxInches(1), PptxInches(4), PptxInches(2))
    paragraph = box.text_frame.paragraphs[0]
    for part in parts:
        if part is BR:
            paragraph.add_line_break()
        else:
            paragraph.add_run().text = part
    p.save(str(f))
    return read_pptx(f).removeprefix("# Slide 1\n\n")


def breaks_odp(parts, f):
    box = OdfTextBox()
    box.addElement(odf_paragraph(parts))
    return read_odp_of(box, f)


BREAK_FORMATS = {"docx": breaks_docx, "odt": breaks_odt, "pptx": breaks_pptx, "odp": breaks_odp}
BREAK_CASES = {
    "one break": (["α", BR, "β"], "α\nβ"),
    "two breaks": (["α", BR, BR, "β"], "α\n\nβ"),
    "three breaks": (["α", BR, BR, BR, "β"], "α\n\nβ"),
    "spaces between two breaks": (["α", BR, "  ", BR, "β"], "α\n\nβ"),
    "breaks at the start and the end": ([BR, BR, "α", BR, BR], "α"),
    "two blank lines between three lines": (["α", BR, BR, "β", BR, BR, BR, "γ"], "α\n\nβ\n\nγ"),
    "one break after an empty line": (["α", BR, BR, "β", BR, "γ"], "α\n\nβ\nγ"),
}


# one break is a new line, two or more are one empty line, in every format
@pytest.mark.parametrize("fmt, case", [pytest.param(fmt, case, id=f"{fmt}, {case}")
                                       for fmt, case in itertools.product(BREAK_FORMATS, BREAK_CASES)])
def test_line_breaks_in_every_format(tmp_path, fmt, case):
    parts, expected = BREAK_CASES[case]
    assert BREAK_FORMATS[fmt](parts, tmp_path / f"breaks.{fmt}") == expected


# ---- links keep their address (D50): the same text in docx, odt, pptx and odp ----
# a paragraph is a list of plain strings and links (pieces of the link text, address); "#..." is a place in the same file
def links_docx(parts, f):
    d = docx.Document()
    p = d.add_paragraph()
    for part in parts:
        if isinstance(part, str):
            p.add_run(part)
            continue
        pieces, url = part
        runs = "".join(f'<w:r><w:t xml:space="preserve">{piece}</w:t></w:r>' for piece in pieces)
        if url.startswith("#"):
            target = f'w:anchor="{url[1:]}"'
        else:
            target = f'r:id="{d.part.relate_to(url, DOCX_RT.HYPERLINK, is_external=True)}"'
        p._p.append(parse_xml(f'<w:hyperlink xmlns:w="{W_NS}" xmlns:r="{R_NS}" {target}>{runs}</w:hyperlink>'))
    d.save(str(f))
    return read_docx(f)


def odf_link_paragraph(parts):
    p = OdfP()
    for part in parts:
        if isinstance(part, str):
            p.addText(part)
            continue
        pieces, url = part
        link = OdfA(href=url, type="simple")
        for piece in pieces:
            link.addElement(OdfSpan(text=piece))
        p.addElement(link)
    return p


def links_odt(parts, f):
    return read_odt_of(odf_link_paragraph(parts), f)


def links_pptx(parts, f):
    p = pptx.Presentation()
    slide = p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK])
    target = p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK])
    paragraph = slide.shapes.add_textbox(PptxInches(1), PptxInches(1), PptxInches(6), PptxInches(1)).text_frame.paragraphs[0]
    for part in parts:
        if isinstance(part, str):
            paragraph.add_run().text = part
            continue
        pieces, url = part
        for piece in pieces:
            run = paragraph.add_run()
            run.text = piece
            run.hyperlink.address = "https://placeholder" if url.startswith("#") else url
            if url.startswith("#"):  # a jump to another slide
                link = run._r.find(pptx_qn("a:rPr")).find(pptx_qn("a:hlinkClick"))
                link.set(pptx_qn("r:id"), slide.part.relate_to(target.part, PPTX_RT.SLIDE))
                link.set("action", "ppaction://hlinksldjump")
    p.save(str(f))
    return read_pptx(f).removeprefix("# Slide 1\n\n").removesuffix("\n\n# Slide 2")


def links_odp(parts, f):
    box = OdfTextBox()
    box.addElement(odf_link_paragraph(parts))
    return read_odp_of(box, f)


LINK_FORMATS = {"docx": links_docx, "odt": links_odt, "pptx": links_pptx, "odp": links_odp}
LINK_CASES = {
    "text is not the address": (["Δες τον ", (["οδηγό"], "https://x.gr/guide"), " για λεπτομέρειες."],
                                "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
    "text is the address": ([(["https://elearn.uoc.gr"], "https://elearn.uoc.gr/")], "https://elearn.uoc.gr"),
    "address without http and www": ([(["csd.uoc.gr"], "http://www.csd.uoc.gr/")], "csd.uoc.gr"),
    "email shown as the address": ([(["maria@uoc.gr"], "mailto:maria@uoc.gr")], "maria@uoc.gr"),
    "email behind a name": (["Γράψε στη ", (["Μαρία"], "mailto:maria@uoc.gr")], "Γράψε στη Μαρία (mailto:maria@uoc.gr)"),
    "link to a place in the same file": (["Δες την ", (["Εισαγωγή"], "#intro")], "Δες την Εισαγωγή"),
    "space at the end of the link text": ([(["εδώ "], "https://x.gr"), "για"], "εδώ (https://x.gr) για"),
    "address written in capitals": ([(["ELEARN.UOC.GR"], "https://elearn.uoc.gr/")], "ELEARN.UOC.GR"),
    "link without text": (["Κείμενο", ([""], "https://x.gr")], "Κείμενο"),
    "space at the start of the link text": (["Δες τον", ([" οδηγό"], "https://x.gr/guide"), " για"],
                                            "Δες τον οδηγό (https://x.gr/guide) για"),
    "link text in two pieces": ([(["οδη", "γό"], "https://x.gr/guide")], "οδηγό (https://x.gr/guide)"),
    "two different links": ([(["α"], "https://a.gr"), " και ", (["β"], "https://b.gr")],
                            "α (https://a.gr) και β (https://b.gr)"),
}


# the address of a link is kept after its text, unless the text already is the address or it is inside the file
@pytest.mark.parametrize("fmt, case", [pytest.param(fmt, case, id=f"{fmt}, {case}")
                                       for fmt, case in itertools.product(LINK_FORMATS, LINK_CASES)])
def test_links_in_every_format(tmp_path, fmt, case):
    parts, expected = LINK_CASES[case]
    assert LINK_FORMATS[fmt](parts, tmp_path / f"links.{fmt}") == expected
