# what only docx has: nested tables, text boxes, fields, comments
import docx
import pytest
from PIL import Image
from docx.oxml import parse_xml
from docx.shared import Inches

from helpers.cases import cases
from helpers.office import W_NS
from rag_fs.ingest.parsers.office import field_address, read_docx


# a table inside a table cell (common in forms)
def test_read_docx_table_inside_a_table_cell(tmp_path):
    d = docx.Document()
    outer = d.add_table(rows=1, cols=2)
    outer.cell(0, 0).text = "Στοιχεία"
    inner = outer.cell(0, 1).add_table(rows=2, cols=2)
    inner.cell(0, 0).text, inner.cell(0, 1).text = "Τηλέφωνο", "Email"
    inner.cell(1, 0).text, inner.cell(1, 1).text = "2810123456", "maria@uoc.gr"
    f = tmp_path / "nested.docx"
    d.save(str(f))

    text = read_docx(f)

    assert "2810123456" in text
    assert "maria@uoc.gr" in text


# word saves a text box twice, we want it once
def test_read_docx_text_box_appears_once(tmp_path):
    d = docx.Document()
    d.add_paragraph("Πριν")
    box = "<w:txbxContent><w:p><w:r><w:t>Κείμενο σε πλαίσιο</w:t></w:r></w:p></w:txbxContent>"
    d.add_paragraph()._p.append(parse_xml(
        f'<w:r xmlns:w="{W_NS}"'
        ' xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
        ' xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
        ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
        ' xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"'
        ' xmlns:v="urn:schemas-microsoft-com:vml">'
        '<mc:AlternateContent>'
        '<mc:Choice Requires="wps"><w:drawing><wp:anchor><wp:docPr id="5" name="Text Box 5"/>'
        '<a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
        f'<wps:wsp><wps:txbx>{box}</wps:txbx><wps:bodyPr/></wps:wsp>'
        '</a:graphicData></a:graphic></wp:anchor></w:drawing></mc:Choice>'
        f'<mc:Fallback><w:pict><v:shape><v:textbox>{box}</v:textbox></v:shape></w:pict></mc:Fallback>'
        '</mc:AlternateContent></w:r>'
    ))
    d.add_paragraph("Μετά")
    f = tmp_path / "textbox.docx"
    d.save(str(f))

    text = read_docx(f)

    assert text.count("Κείμενο σε πλαίσιο") == 1
    assert text.index("Πριν") < text.index("Κείμενο σε πλαίσιο") < text.index("Μετά")


# a document with one paragraph and some raw word xml
def docx_with_xml(tmp_path, first_text, xml_parts, last_text=None, inside=True):
    d = docx.Document()
    p = d.add_paragraph(first_text)
    for xml in xml_parts:
        # add the w: namespace to the first tag
        tag_end = xml.index(" ") if " " in xml.split(">")[0] else xml.index(">")
        element = parse_xml(xml[:tag_end] + f' xmlns:w="{W_NS}"' + xml[tag_end:])
        if inside:
            p._p.append(element)
        else:
            p._p.addnext(element)
    if last_text is not None:
        p.add_run(last_text)
    f = tmp_path / "doc.docx"
    d.save(str(f))
    return f


# text inside content controls, tracked changes and links
@pytest.mark.parametrize("first, xml_parts, last, inside, expected", [
    pytest.param("Αίτηση", ['<w:sdt><w:sdtPr/><w:sdtContent>'
                            '<w:p><w:r><w:t>Όνομα φοιτητή: Μαρία Παπαδάκη</w:t></w:r></w:p>'
                            '</w:sdtContent></w:sdt>'], None, False,
                 "Αίτηση\n\nΌνομα φοιτητή: Μαρία Παπαδάκη",
                 id="content control around paragraphs"),
    pytest.param("Ημερομηνία: ", ['<w:sdt><w:sdtPr/><w:sdtContent>'
                                  '<w:r><w:t>15/06/2026</w:t></w:r></w:sdtContent></w:sdt>'], None, True,
                 "Ημερομηνία: 15/06/2026",
                 id="content control inside a paragraph"),
    pytest.param("Η προθεσμία είναι ",
                 ['<w:del w:id="1" w:author="A" w:date="2026-01-01T00:00:00Z">'
                  '<w:r><w:delText>η Δευτέρα</w:delText></w:r></w:del>',
                  '<w:ins w:id="2" w:author="A" w:date="2026-01-01T00:00:00Z">'
                  '<w:r><w:t>η Τρίτη</w:t></w:r></w:ins>'], ".", True,
                 "Η προθεσμία είναι η Τρίτη.",
                 id="tracked changes give the current text"),
    pytest.param("Δες ", ['<w:hyperlink w:anchor="top"><w:r><w:t>τον οδηγό</w:t></w:r></w:hyperlink>'],
                 " για λεπτομέρειες.", True, "Δες τον οδηγό για λεπτομέρειες.", id="hyperlink text"),
    pytest.param("α", ['<w:r><w:br w:type="page"/><w:t>β</w:t></w:r>'], None, True, "α\nβ", id="page break inside a paragraph"),
    pytest.param("e", ['<w:r><w:noBreakHyphen/><w:t>mail soft</w:t><w:softHyphen/><w:t>ware</w:t></w:r>'], None, True,
                 "e-mail software", id="non-breaking and soft hyphen"),
    pytest.param("α", ['<w:ins w:id="5" w:author="A" w:date="2026-01-01T00:00:00Z"><w:r><w:tab/><w:t>β</w:t><w:br/><w:t>γ</w:t></w:r></w:ins>'], None, True,
                 "α\tβ\nγ", id="tab and line break inside an insertion"),
    pytest.param("Πρώτα ", ['<w:moveFrom w:id="6" w:author="A" w:date="2026-01-01T00:00:00Z"><w:r><w:t>παλιά θέση </w:t></w:r></w:moveFrom>',
                            '<w:moveTo w:id="7" w:author="A" w:date="2026-01-01T00:00:00Z"><w:r><w:t>νέα θέση</w:t></w:r></w:moveTo>'], None, True,
                 "Πρώτα νέα θέση", id="moved text appears once"),
    pytest.param("Συνάντηση στο ", ['<w:smartTag w:uri="urn:x" w:element="place"><w:r><w:t>Ηράκλειο</w:t></w:r>'
                                    '</w:smartTag>'], None, True, "Συνάντηση στο Ηράκλειο", id="smart tag"),
    pytest.param("Σελίδα ", ['<w:fldSimple w:instr=" PAGE "><w:r><w:t>3</w:t></w:r></w:fldSimple>'], None, True,
                 "Σελίδα 3", id="simple field shows its result"),
    pytest.param("Βλ. ", ['<w:r><w:fldChar w:fldCharType="begin"/></w:r>',
                          '<w:r><w:instrText xml:space="preserve"> REF _Ref1 \\h </w:instrText></w:r>',
                          '<w:r><w:fldChar w:fldCharType="separate"/></w:r>', '<w:r><w:t>Πίνακας 2</w:t></w:r>',
                          '<w:r><w:fldChar w:fldCharType="end"/></w:r>'], None, True, "Βλ. Πίνακας 2",
                 id="field result yes, field code no"),
    pytest.param("Κείμενο", ['<w:commentRangeStart w:id="0"/>', '<w:r><w:t xml:space="preserve"> με σχόλιο</w:t></w:r>',
                             '<w:commentRangeEnd w:id="0"/>', '<w:r><w:commentReference w:id="0"/></w:r>'], None, True,
                 "Κείμενο με σχόλιο", id="comment marks are not text"),
    pytest.param("Κείμενο", [f'<w:p><w:pPr><w:rPr><w:del w:id="3" w:author="A" w:date="2026-01-01T00:00:00Z"/></w:rPr></w:pPr><w:del w:id="4" w:author="A" w:date="2026-01-01T00:00:00Z">'
                             '<w:r><w:delText>σβησμένη παράγραφος</w:delText></w:r></w:del></w:p>'], None, False,
                 "Κείμενο", id="deleted paragraph"),
    pytest.param("Κείμενο", ['<w:sdt><w:sdtPr><w:docPartObj><w:docPartGallery w:val="Table of Contents"/>'
                             '<w:docPartUnique/></w:docPartObj></w:sdtPr><w:sdtContent><w:p><w:r><w:t>Εισαγωγή 1</w:t>'
                             '</w:r></w:p></w:sdtContent></w:sdt>'], None, False, "Κείμενο", id="table of contents"),
    pytest.param("Βαθμοί", ['<w:sdt><w:sdtPr/><w:sdtContent><w:tbl><w:tblPr/><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid><w:tr><w:tc><w:p><w:r><w:t>Όνομα</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Βαθμός</w:t></w:r></w:p></w:tc></w:tr><w:tr><w:tc><w:p><w:r><w:t>Μαρία</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>9</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:sdtContent></w:sdt>'], None, False,
                 "Βαθμοί\n\nΌνομα: Μαρία; Βαθμός: 9", id="content control around a table"),
    pytest.param("Κείμενο", ['<w:r xmlns:v="urn:schemas-microsoft-com:vml"><w:pict><v:shape><v:textbox><w:txbxContent><w:p><w:r><w:t>Πλαίσιο</w:t></w:r></w:p></w:txbxContent></v:textbox></v:shape></w:pict></w:r>'],
                 None, True, "Πλαίσιο\n\nΚείμενο", id="text box of old word (vml only)"),
    pytest.param("", ['<w:r xmlns:v="urn:schemas-microsoft-com:vml"><w:pict><v:shape><v:textbox><w:txbxContent><w:p><w:r><w:t>Έξω</w:t></w:r><w:r><w:pict><v:shape><v:textbox><w:txbxContent><w:p><w:r><w:t>Μέσα</w:t></w:r></w:p></w:txbxContent></v:textbox></v:shape></w:pict></w:r></w:p></w:txbxContent></v:textbox></v:shape></w:pict></w:r>'],
                 None, True, "Μέσα\n\nΈξω", id="text box inside a text box"),
    pytest.param("", ['<w:r xmlns:v="urn:schemas-microsoft-com:vml" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"><w:pict><v:shape><v:textbox><w:txbxContent><w:p><w:r><w:drawing><wp:inline><wp:docPr id="1" name="P" descr="Λογότυπο"/></wp:inline></w:drawing></w:r></w:p></w:txbxContent></v:textbox></v:shape></w:pict></w:r>'],
                 None, True, "[Image: Λογότυπο]", id="picture inside a text box"),
    pytest.param("α", ['<w:r><w:t/><w:t>β</w:t></w:r>'], None, True, "αβ", id="empty w:t"),
    pytest.param("Κείμενο", ['<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"><mc:Choice Requires="w14"><w:p><w:r><w:t>Νέα μορφή</w:t></w:r></w:p>'
                             '</mc:Choice><mc:Fallback><w:p><w:r><w:t>Νέα μορφή</w:t></w:r></w:p></mc:Fallback>'
                             '</mc:AlternateContent>'], None, False, "Κείμενο\n\nΝέα μορφή",
                 id="paragraph written twice for old word"),
    pytest.param("Κείμενο", ['<w:sdt><w:sdtPr><w:alias w:val="Σώμα"/></w:sdtPr><w:sdtContent>'
                             '<w:sdt><w:sdtPr><w:docPartObj><w:docPartGallery w:val="Table of Contents"/></w:docPartObj>'
                             '</w:sdtPr><w:sdtContent><w:p><w:r><w:t>Εισαγωγή 1</w:t></w:r></w:p></w:sdtContent></w:sdt>'
                             '<w:p><w:r><w:t>Το σώμα της εργασίας</w:t></w:r></w:p></w:sdtContent></w:sdt>'], None, False,
                 "Κείμενο\n\nΤο σώμα της εργασίας", id="table of contents inside another content control"),
])
def test_read_docx_text_inside_other_elements(tmp_path, first, xml_parts, last, inside, expected):
    assert read_docx(docx_with_xml(tmp_path, first, xml_parts, last, inside)) == expected


# rows word repeats at the top of every page are the header; google writes w:val="0" on every row
@pytest.mark.parametrize("rows, marks, expected", [
    ([["2023", "2024"], ["120", "340"]], [], "2023 | 2024\n120 | 340"),
    ([["2023", "2024"], ["120", "340"]], [None], "2023: 120; 2024: 340"),
    ([["2023", "2024"], ["120", "340"]], ["0", "0"], "2023 | 2024\n120 | 340"),
    ([["2023", "2024"], ["120", "340"]], ["false"], "2023 | 2024\n120 | 340"),
    ([["Βαθμοί", "Βαθμοί"], ["Γραπτό", "Προφορικό"], ["9", "8"]], ["1", "true"],
                 "Βαθμοί - Γραπτό: 9; Βαθμοί - Προφορικό: 8"),
    pytest.param([["2023", "2024"], ["120", "340"], ["150", "360"]], ["0", None],
                 "2023 | 2024\n120 | 340\n150 | 360"),
], ids=["no mark", "marked", "google: val 0", "val false", "two marked rows", "only rows at the top count"])
def test_read_docx_table_header_rows(tmp_path, rows, marks, expected):
    d = docx.Document()
    table = d.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    for row, value in zip(table.rows, marks):
        val = "" if value is None else f' w:val="{value}"'
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader xmlns:w="{W_NS}"{val}/>'))
    f = tmp_path / "header.docx"
    d.save(str(f))

    assert read_docx(f) == expected


# the alt text of a picture: the description, else the title (like odt)
@pytest.mark.parametrize("descr, title, expected", [
    ("Διάγραμμα", "Λογότυπο", "[Image: Διάγραμμα]"),
    ("", "Λογότυπο", "[Image: Λογότυπο]"),
    ("", "", ""),
])
def test_read_docx_picture_alt_text(tmp_path, descr, title, expected):
    image = tmp_path / "img.png"
    Image.new("RGB", (60, 30), "white").save(image)
    d = docx.Document()
    d.add_picture(str(image), width=Inches(1))
    d.inline_shapes[-1]._inline.docPr.set("descr", descr)
    d.inline_shapes[-1]._inline.docPr.set("title", title)
    f = tmp_path / "picture.docx"
    d.save(str(f))

    assert read_docx(f) == expected


# a heading style inside a table cell is not a heading of the document
def test_read_docx_heading_inside_a_cell(tmp_path):
    d = docx.Document()
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text, table.cell(1, 0).text = "Ενότητα", "Σημείωση", "Α"
    table.cell(1, 1).paragraphs[0].text = "Τίτλος"
    table.cell(1, 1).paragraphs[0].style = "Heading 1"
    f = tmp_path / "cell.docx"
    d.save(str(f))

    assert read_docx(f) == "Ενότητα: Α; Σημείωση: Τίτλος"


# the runs of a field: begin, its code (in pieces), separate, its result (in pieces), end
def field(code, result, end=True):
    codes = code if isinstance(code, list) else [code]
    results = result if isinstance(result, list) else [result]
    runs = ['<w:r><w:fldChar w:fldCharType="begin"/></w:r>']
    runs += [f'<w:r><w:instrText xml:space="preserve">{c}</w:instrText></w:r>' for c in codes]
    runs += ['<w:r><w:fldChar w:fldCharType="separate"/></w:r>']
    runs += [f'<w:r><w:t xml:space="preserve">{r}</w:t></w:r>' for r in results]
    if end:
        runs += ['<w:r><w:fldChar w:fldCharType="end"/></w:r>']
    return runs


# a field of one tag: its code is in w:instr, its result inside
def simple_field(code, result):
    instr = code.replace('"', "&quot;")  # quotes inside an attribute
    return [f'<w:fldSimple w:instr="{instr}"><w:r><w:t>{result}</w:t></w:r></w:fldSimple>']


# (xml parts of the paragraph between "Δες τον " and " για λεπτομέρειες.", text)
FIELD_LINK_CASES = {
    "link field": (field(' HYPERLINK "https://x.gr/guide" ', "οδηγό"),
                   "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
    "code of the field in two pieces": (field([' HYPERLINK "https://x.gr/', 'guide" '], "οδηγό"),
                                        "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
    "result of the field in two pieces": (field(' HYPERLINK "https://x.gr/guide" ', ["οδη", "γό"]),
                                          "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
    "tooltip after the address": (field(' HYPERLINK "https://x.gr/guide" \\o "Ο οδηγός του μαθήματος" ', "οδηγό"),
                                  "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
    "address without quotes": (field(" HYPERLINK https://x.gr/guide ", "οδηγό"),
                               "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
    "field code in small letters": (field(' hyperlink "https://x.gr/guide" ', "οδηγό"),
                                    "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
    "email field": (field(' HYPERLINK "mailto:maria@uoc.gr" ', "Μαρία"),
                    "Δες τον Μαρία (mailto:maria@uoc.gr) για λεπτομέρειες."),
    "simple link field": (simple_field(' HYPERLINK "https://x.gr/guide" ', "οδηγό"),
                          "Δες τον οδηγό (https://x.gr/guide) για λεπτομέρειες."),
}


# (xml parts, text) fields that add no address
FIELD_KEPT = {
    "link to a bookmark in the file": (field(' HYPERLINK \\l "_Toc1" ', "οδηγό"), "Δες τον οδηγό για λεπτομέρειες."),
    "result is the address": (field(' HYPERLINK "https://x.gr/guide" ', "https://x.gr/guide"),
                              "Δες τον https://x.gr/guide για λεπτομέρειες."),
    "other field": (field(" REF _Ref1 \\h ", "οδηγό"), "Δες τον οδηγό για λεπτομέρειες."),
    "simple field that is not a link": (simple_field(" PAGE ", "3"), "Δες τον 3 για λεπτομέρειες."),
    "field with no end keeps its result": (field(' HYPERLINK "https://x.gr/guide" ', "οδηγό", end=False),
                                           "Δες τον οδηγό για λεπτομέρειες."),
}


@cases("xml_parts, expected", {**FIELD_LINK_CASES, **FIELD_KEPT})
def test_read_docx_link_fields(tmp_path, xml_parts, expected):
    assert read_docx(docx_with_xml(tmp_path, "Δες τον ", xml_parts, " για λεπτομέρειες.")) == expected


# two link fields in one paragraph keep each its own address
def test_read_docx_two_link_fields(tmp_path):
    parts = field(' HYPERLINK "https://a.gr" ', "α") + ['<w:r><w:t xml:space="preserve"> και </w:t></w:r>']
    parts += field(' HYPERLINK "https://b.gr" ', "β")
    assert read_docx(docx_with_xml(tmp_path, "Δες ", parts, ".")) == "Δες α (https://a.gr) και β (https://b.gr)."


# a field inside the result of a link field: the inner result is part of the link text
def test_read_docx_field_inside_a_link_field(tmp_path):
    inner = field(" PAGE ", "3")
    parts = field(' HYPERLINK "https://x.gr/guide" ', "σελίδα ")[:-1] + inner + ['<w:r><w:fldChar w:fldCharType="end"/></w:r>']
    assert read_docx(docx_with_xml(tmp_path, "Δες τη ", parts, ".")) == "Δες τη σελίδα 3 (https://x.gr/guide)."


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
