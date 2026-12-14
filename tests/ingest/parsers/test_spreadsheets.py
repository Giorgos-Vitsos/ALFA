# xlsx, xls and csv
import datetime
import zipfile

import openpyxl
import pytest
from openpyxl.worksheet.hyperlink import Hyperlink

from helpers.cases import cases
from helpers.office import EXPECTED_TWO_SHEETS, EXPECTED_XLS, EXPENSES, INCOME, make_ods, make_xlsx
from helpers.parsing import FIXTURES, parse_one
from rag_fs.config import CorpusConfig
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.parsers import parse_file, tabular
from rag_fs.ingest.parsers.tabular import read_csv, read_xls, read_xlsx


# csv and tsv files
@pytest.mark.parametrize("name, data, expected", [
    ("greek.csv", "Ημερομηνία;Κατηγορία;Ποσό\n2024-03-01;Ρεύμα;54,5\n".encode("cp1253"),
     "Ημερομηνία: 2024-03-01; Κατηγορία: Ρεύμα; Ποσό: 54,5"),
    ("address.csv", b'date,address,amount\n2024-03-01,"Knossou 5, Heraklion",54\n',
     "date: 2024-03-01; address: Knossou 5, Heraklion; amount: 54"),
    ("table.tsv", b"a\tb\n1\t2\n", "a: 1; b: 2"),
    ("names.csv", b"name\nmaria\ngiorgos\n", "name\nmaria\ngiorgos"),
    ("excel.csv", "Όνομα;Βαθμός\r\nΜαρία;9\r\n".encode("utf-8-sig"), "Όνομα: Μαρία; Βαθμός: 9"),  # with BOM
    ("lf.csv", b'name,comment\r\nmaria,"first line\nsecond line"\r\n',      # Excel, LibreOffice
     "name: maria; comment: first line / second line"),
    ("crlf.csv", b'name,comment\r\nmaria,"first line\r\nsecond line"\r\n',  # Windows editor
     "name: maria; comment: first line / second line"),
    ("bills.csv", "Περιγραφή;Ποσό\n\"Ρεύμα, νερό, τηλέφωνο\";54\n\"Ενοίκιο, κοινόχρηστα\";400\n".encode(),
     "Περιγραφή: Ρεύμα, νερό, τηλέφωνο; Ποσό: 54\nΠεριγραφή: Ενοίκιο, κοινόχρηστα; Ποσό: 400"),
    # pandas index column
    ("pandas.csv", b",city,population\n0,Heraklion,180000\n1,Chania,110000\n",
     "col1: 0; city: Heraklion; population: 180000\ncol1: 1; city: Chania; population: 110000"),
    ("pandas_gap.csv", b",city,population\n0,Heraklion,\n1,Chania,110000\n",
     "col1: 0; city: Heraklion\ncol1: 1; city: Chania; population: 110000"),
    ("ragged.csv", b"name,grade\nmaria,9,excellent\n", "name: maria; grade: 9; col3: excellent"),
])
def test_read_csv(tmp_path, name, data, expected):
    f = tmp_path / name
    f.write_bytes(data)

    assert read_csv(f) == expected


# every sheet becomes a block with its name, empty sheets are left out
def test_read_xlsx_all_sheets_and_skips_empty_ones(tmp_path):
    f = tmp_path / "book.xlsx"
    make_xlsx(f, [("Έξοδα", EXPENSES), ("Κενό", []), ("Έσοδα", INCOME)])

    assert read_xlsx(f) == EXPECTED_TWO_SHEETS


# old .xls file: dates and numbers come out like in xlsx
def test_read_xls_dates_numbers_and_sheets():
    assert read_xls(FIXTURES / "expenses.xls") == EXPECTED_XLS


# a line break inside an excel cell becomes " / "
def test_read_xlsx_cell_with_windows_line_break(tmp_path):
    f = tmp_path / "notes.xlsx"
    make_xlsx(f, [("Σημειώσεις", [["Όνομα", "Σχόλιο"], ["Μαρία", "πρώτη γραμμή\r\nδεύτερη γραμμή"]])])

    assert read_xlsx(f) == "# Sheet: Σημειώσεις\nΌνομα: Μαρία; Σχόλιο: πρώτη γραμμή / δεύτερη γραμμή"


# for a formula we take the result excel saved, not the formula
def test_read_xlsx_formula_uses_the_value_excel_saved(tmp_path):
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Τιμές"
    sheet.append(["Τεμάχια", "Τιμή", "Σύνολο"])
    sheet.append([2, 5, "=A2*B2"])
    plain = tmp_path / "plain.xlsx"
    book.save(plain)
    # add the result that excel saves next to the formula
    f = tmp_path / "formula.xlsx"
    with zipfile.ZipFile(plain) as src, zipfile.ZipFile(f, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                assert b"<f>A2*B2</f><v></v>" in data
                data = data.replace(b"<f>A2*B2</f><v></v>", b"<f>A2*B2</f><v>10</v>")
            dst.writestr(item, data)

    assert read_xlsx(f) == "# Sheet: Τιμές\nΤεμάχια: 2; Τιμή: 5; Σύνολο: 10"


# parse_file sends xlsx, ods and csv to the table readers
def test_parse_file_uses_the_tabular_readers(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    make_xlsx(root / "book.xlsx", [("Έξοδα", EXPENSES)])
    make_ods(root / "book.ods", [("Έσοδα", INCOME)])
    (root / "data.csv").write_bytes(b"a;b\n1;2\n")

    docs = {}
    for scanned in scan(CorpusConfig(roots=[root])).files:
        docs[scanned.rel_path.name] = parse_file(scanned)

    assert docs["book.xlsx"].raw_text.startswith("# Sheet: Έξοδα")
    assert docs["book.ods"].raw_text.startswith("# Sheet: Έσοδα")
    assert docs["data.csv"].raw_text == "a: 1; b: 2"
    for doc in docs.values():
        assert doc.content_type == "tabular"
        assert doc.parse_status == "ok"


# an xlsx with one sheet per (name, rows, links); links maps a cell like "B2" to its address
def linked_xlsx(path, sheets):
    book = openpyxl.Workbook()
    book.remove(book.worksheets[0])
    for name, rows, links in sheets:
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
        for cell, address in links.items():
            if address.startswith("#"):
                sheet[cell].hyperlink = Hyperlink(ref=cell, location=address[1:])
            else:
                sheet[cell].hyperlink = address
    book.save(path)
    return read_xlsx(path)


COURSES = [["Μάθημα", "Σελίδα"], ["ΗΥ-252", "Ιστοσελίδα"]]

# (sheets, text)
XLSX_LINK_CASES = {
    "cell with a link": (
        [("Μαθήματα", COURSES, {"B2": "https://www.csd.uoc.gr/~hy252"})],
        "# Sheet: Μαθήματα\nΜάθημα: ΗΥ-252; Σελίδα: Ιστοσελίδα (https://www.csd.uoc.gr/~hy252)"),
    "email link": (
        [("Επαφές", [["Όνομα", "Email"], ["Γραμματεία", "Γράψτε μας"]], {"B2": "mailto:secretary@csd.uoc.gr"})],
        "# Sheet: Επαφές\nΌνομα: Γραμματεία; Email: Γράψτε μας (mailto:secretary@csd.uoc.gr)"),
    "number with a link": (
        [("Βαθμοί", [["Μάθημα", "Βαθμός"], ["ΗΥ-252", 9]], {"B2": "https://elearn.uoc.gr/grades"})],
        "# Sheet: Βαθμοί\nΜάθημα: ΗΥ-252; Βαθμός: 9 (https://elearn.uoc.gr/grades)"),
    "each sheet has its own links": (
        [("Α", [["Μάθημα", "Σελίδα"], ["ΗΥ-100", "Πρώτη"]], {"B2": "https://a.gr"}),
         ("Β", [["Μάθημα", "Σελίδα"], ["ΗΥ-200", "Δεύτερη"]], {"B2": "https://b.gr"})],
        "# Sheet: Α\nΜάθημα: ΗΥ-100; Σελίδα: Πρώτη (https://a.gr)\n\n# Sheet: Β\nΜάθημα: ΗΥ-200; Σελίδα: Δεύτερη (https://b.gr)"),
    "two links in one sheet": (
        [("Μαθήματα", [["Μάθημα", "Σελίδα"], ["ΗΥ-100", "Πρώτη"], ["ΗΥ-200", "Δεύτερη"]],
          {"B2": "https://a.gr", "B3": "https://b.gr"})],
        "# Sheet: Μαθήματα\nΜάθημα: ΗΥ-100; Σελίδα: Πρώτη (https://a.gr)\nΜάθημα: ΗΥ-200; Σελίδα: Δεύτερη (https://b.gr)"),
}


# (sheets, text) links that add nothing
XLSX_LINK_KEPT = {
    "link that is the text of the cell is not written twice": (
        [("Μαθήματα", [["Μάθημα", "Σελίδα"], ["ΗΥ-252", "https://www.csd.uoc.gr/~hy252"]], {"B2": "https://www.csd.uoc.gr/~hy252"})],
        "# Sheet: Μαθήματα\nΜάθημα: ΗΥ-252; Σελίδα: https://www.csd.uoc.gr/~hy252"),
    "link to a place in the workbook is left out": (
        [("Μαθήματα", COURSES, {"B2": "#Βαθμοί!A1"})],
        "# Sheet: Μαθήματα\nΜάθημα: ΗΥ-252; Σελίδα: Ιστοσελίδα"),
}


@cases("sheets, expected", {**XLSX_LINK_CASES, **XLSX_LINK_KEPT})
def test_read_xlsx_links(tmp_path, sheets, expected):
    assert linked_xlsx(tmp_path / "links.xlsx", sheets) == expected


# a date with a link is written like any date
def test_read_xlsx_date_with_a_link(tmp_path):
    rows = [["Ημερομηνία", "Θέμα"], [datetime.datetime(2024, 3, 1), "Εξέταση"]]
    text = linked_xlsx(tmp_path / "dates.xlsx", [("Πρόγραμμα", rows, {"A2": "https://www.csd.uoc.gr/exams"})])
    assert text == "# Sheet: Πρόγραμμα\nΗμερομηνία: 2024-03-01 (https://www.csd.uoc.gr/exams); Θέμα: Εξέταση"


# a merged cell with a link has the link in every cell it covers
def test_read_xlsx_merged_cell_with_a_link(tmp_path):
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Βαθμοί"
    for row in [["Όνομα", "Πρόοδος", "Τελικό"], ["Μαρία", "Προφίλ", None]]:
        sheet.append(row)
    sheet["B2"].hyperlink = "https://elearn.uoc.gr/maria"
    sheet.merge_cells("B2:C2")
    f = tmp_path / "merged.xlsx"
    book.save(f)
    assert read_xlsx(f) == ("# Sheet: Βαθμοί\nΌνομα: Μαρία; Πρόοδος: Προφίλ (https://elearn.uoc.gr/maria); "
                            "Τελικό: Προφίλ (https://elearn.uoc.gr/maria)")


# a link on a cell outside the data of the sheet is left out, the file still reads
def test_read_xlsx_link_outside_the_data(tmp_path):
    linked_xlsx(tmp_path / "plain.xlsx", [("Μαθήματα", COURSES, {"B2": "https://www.csd.uoc.gr/~hy252"})])
    f = tmp_path / "outside.xlsx"
    with zipfile.ZipFile(tmp_path / "plain.xlsx") as zin, zipfile.ZipFile(f, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = data.replace(b'ref="B2"', b'ref="H40"')
            zout.writestr(item, data)
    assert read_xlsx(f) == "# Sheet: Μαθήματα\nΜάθημα: ΗΥ-252; Σελίδα: Ιστοσελίδα"


# a sheet without links reads as before
def test_read_xlsx_without_links(tmp_path):
    assert linked_xlsx(tmp_path / "plain.xlsx", [("Μαθήματα", COURSES, {})]) == "# Sheet: Μαθήματα\nΜάθημα: ΗΥ-252; Σελίδα: Ιστοσελίδα"


# links from the sheet xml: tags cut between two chunks, and tags with a prefix
@pytest.mark.parametrize("chunk, prefix", [(7, ""), (1024 * 1024, "x:")], ids=["tiny chunks", "x: prefix"])
def test_read_xlsx_links_from_the_xml(tmp_path, monkeypatch, chunk, prefix):
    linked_xlsx(tmp_path / "plain.xlsx", [("Μαθήματα", COURSES, {"B2": "https://www.csd.uoc.gr/~hy252"})])
    f = tmp_path / "linked.xlsx"
    with zipfile.ZipFile(tmp_path / "plain.xlsx") as zin, zipfile.ZipFile(f, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                ns = b'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
                data = data.replace(ns, ns + b" " + ns.replace(b"xmlns", b"xmlns:x"), 1)
                data = data.replace(b"<hyperlink ", f"<{prefix}hyperlink ".encode())
            zout.writestr(item, data)
    monkeypatch.setattr(tabular, "MB", chunk)
    assert read_xlsx(f) == "# Sheet: Μαθήματα\nΜάθημα: ΗΥ-252; Σελίδα: Ιστοσελίδα (https://www.csd.uoc.gr/~hy252)"


# fixes from the first scan of the corpus (D99, 03/11)


# a csv with the line ends of the old Mac (a \r alone): one row per line, not a failure
def test_read_csv_old_mac_line_ends(tmp_path):
    doc = parse_one(tmp_path, "grades.csv", b"Name,Grade\rMaria,9\rNikos,7\r")
    assert (doc.parse_status, doc.raw_text) == ("ok", "Name: Maria; Grade: 9\nName: Nikos; Grade: 7")
