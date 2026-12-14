# rows and cells to text: values, headers, pivots and merged cells
import datetime
import itertools

import pytest

from rag_fs.ingest.parsers import tables
from rag_fs.ingest.parsers.tables import cell_to_str, fill_merged, format_rows


# how one cell value becomes text
@pytest.mark.parametrize("value, expected", [
    (None, ""),
    (datetime.datetime(2024, 3, 1), "2024-03-01"),
    (datetime.datetime(2024, 3, 1, 14, 30), "2024-03-01 14:30:00"),
    (54, "54"),
    (54.0, "54"),
    (12.5, "12.5"),
    ("  Ρεύμα  ", "Ρεύμα"),
    ("line one\nline two", "line one / line two"),
    ("line one\r\nline two", "line one / line two"),   # Windows
    ("line one\rline two", "line one / line two"),     # old Mac
    *[pytest.param(value, expected, id=name) for name, value, expected in [
        # google docs leaves empty paragraphs inside table cells
        ("empty paragraphs at the end", "ε) Ραντεβού\n\n\n", "ε) Ραντεβού"),
        ("empty paragraph between", "α) one\n\nβ) two", "α) one / β) two"),
        ("empty and blank first", "\n  \nline", "line"),
        ("spaces around the break", "line one  \n  line two", "line one / line two"),
        ("empty windows line", "a\r\n\r\nb", "a / b"),
    ]],
])
def test_cell_to_str(value, expected):
    assert cell_to_str(value) == expected


# what counts as a value and what as a name
@pytest.mark.parametrize("cell, expected", [
    ("180000", True), ("54,5", True), ("2024-03-01", True), ("01/03/2024", True), ("€54", True),
    ("ΗΥ100", False), ("Όνομα", False), ("", False), ("N/A", False),
])
def test_looks_like_value(cell, expected):
    assert tables.looks_like_value(cell) == expected


N = None

# known limit: in a table of words, a totals row with numbers looks like the first data row
TOTALS_LIMIT = pytest.mark.xfail(strict=True, reason="L29 limit: words table with a numeric totals row")

# (rows, header_rows, expected text)
FORMAT_ROWS = [
    pytest.param([("Ημερομηνία", "Κατηγορία", "Ποσό"), (datetime.datetime(2024, 3, 1), "Ρεύμα", 54),
                  (None, None, None), ("2024-04-01", "Νερό", 12.5)], 0,
                 "Ημερομηνία: 2024-03-01; Κατηγορία: Ρεύμα; Ποσό: 54\n"
                 "Ημερομηνία: 2024-04-01; Κατηγορία: Νερό; Ποσό: 12.5",
                 id="first row is the header, empty rows dropped"),
    pytest.param([[N, N, N, N, N, N, N],
                  [N, "CS-209: English IV, Spring 2026", N, N, N, N, N],
                  [N, N, "TEAM MEMBERS", "Paper", N, "Phases", N],
                  [N, "TEAM #", "NAMES & AM", "Link", "A+B", "C+D", "TOTAL"],
                  [N, 1, "Aggelos Papanikolaou - 5601 (leader)\nEirini Lyroni - 5690",
                   "https://doi.org/10.1145/3635636.3656185", N, N, N]], 0,
                 "CS-209: English IV, Spring 2026\n"
                 "TEAM MEMBERS | Paper | Phases\n"
                 "TEAM #: 1; NAMES & AM: Aggelos Papanikolaou - 5601 (leader) / Eirini Lyroni - 5690; "
                 "Link: https://doi.org/10.1145/3635636.3656185\n"
                 "A+B | C+D | TOTAL",
                 id="title rows above the header are kept as text"),
    pytest.param([("Ημερομηνία", "Κατηγορία", None), ("2024-03-15", None, 20)], 0,
                 "Ημερομηνία: 2024-03-15; col3: 20\nΚατηγορία",
                 id="empty header cell gets a column name"),
    pytest.param([("A", "B", "C"), ("1",)], 0, "A: 1\nB | C", id="short rows do not crash"),
    pytest.param([("Προϊόν", "Ποσότητα", "Τιμή")], 0, "Προϊόν | Ποσότητα | Τιμή", id="only the header"),
    pytest.param([("Ψώνια",), ("γάλα",), ("ψωμί",)], 0, "Ψώνια\nγάλα\nψωμί",
                 id="single column is not a table"),
    pytest.param([], 0, "", id="empty sheet"),
    pytest.param([(None, None), ("", "")], 0, "", id="sheet of empty cells"),
    pytest.param([("Ημερομηνία", "Περιγραφή"), ("2024-03-01", "Ρεύμα", "πληρώθηκε")], 0,
                 "Ημερομηνία: 2024-03-01; Περιγραφή: Ρεύμα; col3: πληρώθηκε",
                 id="wider data row with a date does not become the header"),
    pytest.param([("Οικογενειακά", "έξοδα"), ("", "Κατηγορία", "Ποσό"), ("2024-03-01", "Ρεύμα", "54")], 0,
                 "Οικογενειακά | έξοδα\ncol1: 2024-03-01; Κατηγορία: Ρεύμα; Ποσό: 54",
                 id="climbing stops at the header, not at a title above it"),
    pytest.param([("Οικογενειακά", "έξοδα"), ("", "Κατηγορία", "Ποσό"), ("2024-03-01", "Ρεύμα")], 0,
                 "Οικογενειακά | έξοδα\ncol1: 2024-03-01; Κατηγορία: Ρεύμα\nΠοσό",
                 id="title as full as the header and the data"),
    pytest.param([("Όνομα", "Βαθμός"), ("Μαρία", "9"), ("Νίκος", "απών"), ("Ελένη", "8")], 0,
                 "Όνομα: Μαρία; Βαθμός: 9\nΌνομα: Νίκος; Βαθμός: απών\nΌνομα: Ελένη; Βαθμός: 8",
                 id="data row with only words among the data"),
    pytest.param([("Περιοχή", "2023", "2024"), ("Κρήτη", "άγνωστο", "άγνωστο"), ("Αττική", "120", "150")], 0,
                 "Περιοχή: Κρήτη; 2023: άγνωστο; 2024: άγνωστο\nΠεριοχή: Αττική; 2023: 120; 2024: 150",
                 id="header with years followed by a row of words"),
    pytest.param([("Όνομα", "Μάθημα", "Βαθμός"), ("Χειμερινό", "εξάμηνο"), ("Μαρία", "ΗΥ100", "9")], 0,
                 "Όνομα: Χειμερινό; Μάθημα: εξάμηνο\nΌνομα: Μαρία; Μάθημα: ΗΥ100; Βαθμός: 9",
                 id="two-cell section row does not hide the header above it"),
    pytest.param([("Πωλήσεις",), ("Περιοχή", "2023", "2024"), ("Κρήτη", "120", "150")], 0,
                 "Πωλήσεις\nΠεριοχή: Κρήτη; 2023: 120; 2024: 150",
                 id="one-cell title above a header with years"),
    pytest.param([("", "Μάθημα", "Βαθμός"), ("Χειμερινό",), ("Μαρία", "ΗΥ100", "9")], 0,
                 "col1: Χειμερινό\ncol1: Μαρία; Μάθημα: ΗΥ100; Βαθμός: 9",
                 id="one-cell section row between the header and the data"),
    pytest.param([("Εξάμηνο", "Χειμερινό"), ("Όνομα", "Μάθημα", "Βαθμός"), ("Μαρία", "ΗΥ100", "9")], 0,
                 "Εξάμηνο | Χειμερινό\nΌνομα: Μαρία; Μάθημα: ΗΥ100; Βαθμός: 9",
                 id="subtitle of words above the header stays a subtitle"),
    pytest.param([("Εξάμηνο", "2024"), ("Όνομα", "Μάθημα", "Βαθμός"), ("Μαρία", "ΗΥ100", "9")], 0,
                 "Εξάμηνο | 2024\nΌνομα: Μαρία; Μάθημα: ΗΥ100; Βαθμός: 9",
                 id="subtitle with a year above the header stays a subtitle"),
    pytest.param([("Όνομα", "Επώνυμο"), ("Μαρία", "Παπαδάκη"), ("Νίκος", "Κωστάκης")], 0,
                 "Όνομα: Μαρία; Επώνυμο: Παπαδάκη\nΌνομα: Νίκος; Επώνυμο: Κωστάκης", id="only words"),
    pytest.param([("Μαρία", "9"), ("Νίκος", "8", "άριστα")], 0, "Μαρία | 9\nΝίκος | 8 | άριστα",
                 id="data rows without a header stay plain"),
    pytest.param([("2024", "120", "340"), ("2025", "150", "380")], 0, "2024 | 120 | 340\n2025 | 150 | 380",
                 id="only numbers: no header"),
    pytest.param([("2024", "120", ""), ("2025", "150", "")], 0, "2024 | 120\n2025 | 150",
                 id="only numbers with an empty trailing column (csv lines ending in a comma)"),
    pytest.param([("Πωλήσεις",), ("", "2023", "2024"), ("Κρήτη", "120", "150")], 0,
                 "Πωλήσεις\ncol1: Κρήτη; 2023: 120; 2024: 150",
                 id="pivot table with a title above"),
    pytest.param([("Όνομα", "Επώνυμο", "Τμήμα"), ("", "Παπαδάκη", "ΗΥ"), ("Νίκος", "Κωστάκης", "ΗΥ")], 0,
                 "Επώνυμο: Παπαδάκη; Τμήμα: ΗΥ\nΌνομα: Νίκος; Επώνυμο: Κωστάκης; Τμήμα: ΗΥ",
                 id="words table where a data row lost its first cell"),
    pytest.param([("Περιοχή", "2023", "2024"), ("Κρήτη", "120", "150"), ("", "130", "160")], 0,
                 "Περιοχή: Κρήτη; 2023: 120; 2024: 150\n2023: 130; 2024: 160",
                 id="a data row without its label is still data"),
    pytest.param([("2023", "2024"), ("120", "150")], 1, "2023: 120; 2024: 150",
                 id="header marked by the file is trusted even if numeric"),
    pytest.param([("Όνομα", "Βαθμοί", "Βαθμοί"), ("Όνομα", "Γραπτό", "Προφορικό"), ("Μαρία", "9", "8")], 2,
                 "Όνομα: Μαρία; Βαθμοί - Γραπτό: 9; Βαθμοί - Προφορικό: 8",
                 id="two header rows are joined per column"),
    pytest.param([("Όνομα", "Βαθμός"), ("Μαρία", "9")], 5, "Όνομα | Βαθμός\nΜαρία | 9",
                 id="header_rows larger than the table"),
    # more real shapes
    pytest.param([("Όνομα", "Βαθμός", "Παρατηρήσεις"), ("Μαρία", "9", ""), ("Νίκος", "7", "")], 0,
                 "Όνομα: Μαρία; Βαθμός: 9\nΌνομα: Νίκος; Βαθμός: 7\nΠαρατηρήσεις",
                 id="name of a column without values is kept"),
    pytest.param([("2024-03-01", "ΔΕΗ", "-54,30"), ("2024-03-02", "Μισθός", "1.200,00")], 0,
                 "2024-03-01 | ΔΕΗ | -54,30\n2024-03-02 | Μισθός | 1.200,00",
                 id="bank export without a header"),
    pytest.param([("", "120", "150"), ("2024", "130", "160")], 0, "120 | 150\n2024 | 130 | 160",
                 id="numbers only, empty first cell: not a pivot"),
    pytest.param([("", "120", "150"), ("", "130", "160")], 0, "120 | 150\n130 | 160",
                 id="numbers with an empty first column"),
    pytest.param([("", "Μήνας", "Ποσό"), ("", "Μάρτιος", "54"), ("", "Απρίλιος", "60")], 0,
                 "Μήνας: Μάρτιος; Ποσό: 54\nΜήνας: Απρίλιος; Ποσό: 60",
                 id="table shifted one column right (column A empty)"),
    pytest.param([("Όνομα", "Τμήμα"), ("Μαρία", "ΗΥ"), ("Νίκος", "ΜΑΘ"), ("ΣΥΝΟΛΟ", "2")], 0,
                 "Όνομα: Μαρία; Τμήμα: ΗΥ\nΌνομα: Νίκος; Τμήμα: ΜΑΘ\nΌνομα: ΣΥΝΟΛΟ; Τμήμα: 2",
                 marks=TOTALS_LIMIT, id="words table with a totals row in capitals"),
    pytest.param([("", "Λίστα", "μαθημάτων"), ("Κωδικός", "Τίτλος", "Διδάσκων", "Εξάμηνο"),
                  ("ΗΥ100", "Εισαγωγή", "Παπαδάκης", "Α")], 0,
                 "Λίστα | μαθημάτων\nΚωδικός: ΗΥ100; Τίτλος: Εισαγωγή; Διδάσκων: Παπαδάκης; Εξάμηνο: Α",
                 id="title starting in column B is not a pivot header"),
]


# a table becomes text
@pytest.mark.parametrize("rows, header_rows, expected", FORMAT_ROWS)
def test_format_rows(rows, header_rows, expected):
    if header_rows:
        assert format_rows(rows, header_rows=header_rows) == expected
    else:
        assert format_rows(rows) == expected


# every combination of a pivot table: corner, column names, row labels, cells
PIVOT_PARTS = {
    "corner": {"empty corner": "", "word corner": "Έτος"},
    "columns": {"places across": ["Κρήτη", "Κέρκυρα"], "years across": ["2023", "2024"]},
    "labels": {"places down": ["Ρόδος", "Κως"], "years down": ["2023", "2024"]},
    "cells": {"numbers": [["120", "80"], ["150", "90"]], "words": [["υψηλή", "χαμηλή"], ["μέτρια", "υψηλή"]]},
}


def pivot_cases():
    cases = []
    for parts in itertools.product(*[d.items() for d in PIVOT_PARTS.values()]):
        (cn, corner), (coln, columns), (ln, labels), (celln, cells) = parts
        # all values and an empty corner: it looks exactly like a table of numbers, nobody can tell
        if not corner and (coln, ln, celln) == ("years across", "years down", "numbers"):
            continue
        rows = [(corner, *columns)] + [(label, *row) for label, row in zip(labels, cells)]
        names = [corner or "col1", *columns]
        lines = ["; ".join(f"{n}: {v}" for n, v in zip(names, row) if v) for row in rows[1:]]
        cases.append(pytest.param(rows, "\n".join(lines), id=", ".join([cn, coln, ln, celln])))
    return cases


@pytest.mark.parametrize("rows, expected", pivot_cases())
def test_format_rows_every_pivot_combination(rows, expected):
    assert format_rows(rows) == expected


# an extra value far down the table becomes col3
def test_format_rows_keeps_values_beyond_the_header_far_down_the_table():
    rows = [
        ("Όνομα", "Βαθμός"),
        *[(f"Φοιτητής {i}", "8") for i in range(1, 11)],
        ("Μαρία", "9", "άριστα"),
    ]

    assert format_rows(rows).splitlines()[-1] == "Όνομα: Μαρία; Βαθμός: 9; col3: άριστα"


# the value of a merge goes into every cell it covers
@pytest.mark.parametrize("rows, merges, expected", [
    ([("a", "b"), ("c", "d")], [], [["a", "b"], ["c", "d"]]),
    ([("a", None, None)], [(0, 0, 0, 2)], [["a", "a", "a"]]),
    ([("a",), ("b",)], [(0, 0, 0, 2)], [["a", "a", "a"], ["b"]]),
    ([("a", "b"), (None, "c")], [(0, 0, 3, 0)], [["a", "b"], ["a", "c"]]),
    ([(54, None), (None, None)], [(0, 0, 1, 1)], [[54, 54], [54, 54]]),
    ([(None, None), ("x", None)], [(0, 0, 0, 1), (1, 0, 1, 1)], [[None, None], ["x", "x"]]),
    ([("a",)], [(3, 0, 4, 1)], [["a"]]),
    ([("a",)], [(0, 2, 0, 3)], [["a"]]),
], ids=["no merges", "across", "past the end of a short row", "past the last row", "raw value kept",
        "empty merge", "merge below the table", "merge right of a short row"])
def test_fill_merged(rows, merges, expected):
    assert fill_merged(rows, merges) == expected


# a name merged over two columns, under it the names of the two columns
def test_merged_header_over_two_rows():
    rows = fill_merged([("Όνομα", "Βαθμοί", None), (None, "Γραπτό", "Προφορικό"), ("Μαρία", "9", "8")],
                               [(0, 0, 1, 0), (0, 1, 0, 2)])

    assert format_rows(rows, header_rows=2) == "Όνομα: Μαρία; Βαθμοί - Γραπτό: 9; Βαθμοί - Προφορικό: 8"
