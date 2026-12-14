# odt: paragraphs, lists, tables, pictures, notes, tracked changes and titles
import itertools
import re
import zipfile

import pytest
from odf.dc import Title as DcTitle
from odf.draw import A as DrawA, G, CustomShape
from odf.office import Annotation, AnnotationEnd
from odf.opendocument import OpenDocumentSpreadsheet, OpenDocumentText
from odf.style import Footer, Header, MasterPage, PageLayout, Style
from odf.svg import Title as SvgTitle
from odf.table import Table as OdfTable
from odf.text import (
    A, H, P as OdfP, S as OdfS, AlphabeticalIndex, Bibliography, Change, ChangeEnd, ChangeStart, Date as TextDate,
    Deletion, IndexBody, IndexTitle, Insertion, LineBreak as OdfLineBreak, List, ListHeader, ListItem,
    NumberedParagraph, Section, Sequence, SoftPageBreak, Span, Tab, TableOfContent, TrackedChanges,
)

from helpers.cases import cases
from helpers.office import EXPECTED_DOCX
from helpers.opendocument import (
    PICTURE, PNG, bullets, change_info, chart, comment, docx_bytes, footnote, heading, image, inside, para, region,
    table, textbox, zip_without_content,
)
from helpers.parsing import built, parse_one
from rag_fs.ingest.parsers import PARSERS
from rag_fs.ingest.parsers.opendocument import read_odf


# writes a text document with these elements in the body
def write_odt(path, *elements, styles=(), auto_styles=(), mimetype=None):
    doc = OpenDocumentText()
    if mimetype:
        doc.mimetype = mimetype
    doc.addPicture(PICTURE, "image/png", PNG)
    for style in styles:
        doc.styles.addElement(style)
    for style in auto_styles:
        doc.automaticstyles.addElement(style)
    for element in elements:
        doc.text.addElement(element)  # pyright: ignore[reportAttributeAccessIssue] (odfpy adds it at runtime)
    doc.save(str(path))
    return path


# the same document as make_docx in helpers/office.py, written by writer
def make_odt(path, mimetype=None):
    return write_odt(
        path,
        heading(1, "Εισαγωγή"),
        para("Πρώτη παράγραφος.", OdfLineBreak(), "Με δεύτερη γραμμή."),
        para(),
        para("   "),
        table([["Όνομα", "Βαθμός"], ["Μαρία", "9"]]),
        heading(2, "Μέθοδος"),
        para(image(desc="Αρχιτεκτονική του συστήματος")),
        para(image(desc="")),
        para("Εικόνα 1: Η ροή των δεδομένων", stylename="Caption"),
        heading(4, "Λεπτομέρειες"),
        para("Τελευταία παράγραφος."),
        mimetype=mimetype,
    )


# the same content gives the same text in odt and in docx
def test_read_odt_gives_the_same_text_as_docx(tmp_path):
    assert read_odf(make_odt(tmp_path / "doc.odt")) == EXPECTED_DOCX


NUMBERS = [["2023", "2024"], ["120", "340"]]

# (elements of the body, expected text); lambdas so every test gets new elements
ODT_CASES = {
    # headings
    "heading levels": (lambda: [heading(1, "Α"), heading(2, "Β"), heading(6, "Γ")], "# Α\n\n## Β\n\n###### Γ"),
    "empty heading is skipped": (lambda: [heading(1), para("Κείμενο")], "Κείμενο"),

    # text inside a paragraph
    "spaces and tabs": (lambda: [para("α", OdfS(c=3), "β", Tab(), "γ")], "α   β\tγ"),
    "text:s without a count is one space": (lambda: [para("α", OdfS(), "β")], "α β"),
    "spaces and new lines in the xml count as one space": (
        lambda: [para("Γεια\n        σου   κόσμε")], "Γεια σου κόσμε"),
    "spaces at the ends of a paragraph are removed": (lambda: [para("  Κείμενο  ")], "Κείμενο"),
    "non-breaking space is kept": (lambda: [para("Σύνολο: 10 €")], "Σύνολο: 10 €"),
    "links, spans and fields": (
        lambda: [para("Δες ", A(href="https://www.uoc.gr", type="simple", text="τον οδηγό"), ", το ",
                      Span(text="έντονο"), " κείμενο και την ", TextDate(text="11/10/2026"), ".")],
        "Δες τον οδηγό (https://www.uoc.gr), το έντονο κείμενο και την 11/10/2026."),
    "soft page break inside a paragraph": (
        lambda: [para("Πρώτο μισό", SoftPageBreak(), " δεύτερο μισό")], "Πρώτο μισό δεύτερο μισό"),
    "soft page break between paragraphs": (lambda: [para("Α"), SoftPageBreak(), para("Β")], "Α\n\nΒ"),

    # lists and sections
    "list items are paragraphs": (lambda: [bullets("Πρώτο", "Δεύτερο")], "Πρώτο\n\nΔεύτερο"),
    "nested list keeps the order": (
        lambda: [inside(List(), inside(ListItem(), OdfP(text="α"), bullets("β")), inside(ListItem(), OdfP(text="γ")))],
        "α\n\nβ\n\nγ"),
    "sections and a section inside a section": (
        lambda: [inside(Section(name="Ενότητα1"), para("Α"), inside(Section(name="Ενότητα2"), para("Β"))),
                 para("Γ")],
        "Α\n\nΒ\n\nΓ"),

    # things that are not the text of the document
    "a comment is not text": (
        lambda: [para("Η προθεσμία είναι ", comment("να το ελέγξω"), "η Τρίτη.")], "Η προθεσμία είναι η Τρίτη."),
    "a comment on a range keeps the range": (
        lambda: [para("Η ", inside(Annotation(name="c1"), OdfP(text="σχόλιο")), "προθεσμία",
                      AnnotationEnd(name="c1"), " λήγει.")],
        "Η προθεσμία λήγει."),
    # same as docx and rtf: footnotes are left out and don't break the sentence
    "a footnote is not glued into the sentence": (
        lambda: [para("Κύρια πρόταση", footnote("1", "Πηγή: ΕΛΣΤΑΤ."), " συνεχίζει.")],
        "Κύρια πρόταση συνεχίζει."),
    "tracked changes give the current text": (
        lambda: [inside(TrackedChanges(),
                        region("ct1", inside(Deletion(), change_info(), OdfP(text="η Δευτέρα"))),
                        region("ct2", inside(Insertion(), change_info())),
                        region("ct3", inside(Deletion(), change_info(), OdfP(text="Διαγραμμένη παράγραφος.")))),
                 para("Η προθεσμία είναι ", Change(changeid="ct1"), ChangeStart(changeid="ct2"), "η Τρίτη",
                      ChangeEnd(changeid="ct2"), "."),
                 para(Change(changeid="ct3"))],
        "Η προθεσμία είναι η Τρίτη."),
    # the table of contents repeats the headings
    "table of contents is skipped": (
        lambda: [inside(TableOfContent(name="Περιεχόμενα1"),
                        inside(IndexBody(), inside(IndexTitle(name="Περιεχόμενα1_Head"), OdfP(text="Περιεχόμενα")),
                               OdfP(text="Εισαγωγή\t1"))),
                 heading(1, "Εισαγωγή")],
        "# Εισαγωγή"),

    # images, text boxes and shapes
    "image alt text from the title": (lambda: [para(image(title="Χάρτης"))], "[Image: Χάρτης]"),
    "image alt text from the description": (lambda: [para(image(desc="Χάρτης"))], "[Image: Χάρτης]"),
    "image without alt text": (lambda: [para(image()), para("Κείμενο")], "Κείμενο"),
    "image with a title and a description uses the description": (
        lambda: [para(image(title="Χάρτης", desc="Χάρτης της Κρήτης"))], "[Image: Χάρτης της Κρήτης]"),
    "a text box with a name is not an image": (
        lambda: [para(inside(textbox(para("Σημείωση")), SvgTitle(text="Πλαίσιο1")))], "Σημείωση"),
    "image with only spaces as alt text": (lambda: [para(image(title="  ", desc="  ")), para("Κείμενο")],
                                           "Κείμενο"),
    # like docx, the image comes before the text of its paragraph
    "image inside a sentence": (
        lambda: [para("Δες την εικόνα", image(desc="Χάρτης"), " παρακάτω.")],
        "[Image: Χάρτης]\n\nΔες την εικόνα παρακάτω."),
    "image with a caption": (
        lambda: [para(textbox(para(image(desc="Χάρτης"), "Εικόνα ",
                                   Sequence(name="Illustration", formula="ooow:Illustration+1", numformat="1",
                                            text="1"),
                                   ": Χάρτης Κρήτης")))],
        "[Image: Χάρτης]\n\nΕικόνα 1: Χάρτης Κρήτης"),
    "text box appears once, in its place": (
        lambda: [para("Πριν"), para(textbox(para("Κείμενο σε πλαίσιο"))), para("Μετά")],
        "Πριν\n\nΚείμενο σε πλαίσιο\n\nΜετά"),
    "text box with two paragraphs": (lambda: [para(textbox(para("α"), para("β")))], "α\n\nβ"),
    "empty text box": (lambda: [para(textbox(para())), para("Κείμενο")], "Κείμενο"),
    "text box anchored to the page": (
        lambda: [textbox(para("Σημείωση"), anchortype="page"), para("Κείμενο")], "Σημείωση\n\nΚείμενο"),
    "shape with text": (
        lambda: [para(inside(CustomShape(width="3cm", height="1cm", anchortype="paragraph"), para("Βέλος")))],
        "Βέλος"),
    "group of shapes": (
        lambda: [para(inside(G(anchortype="paragraph"),
                             inside(CustomShape(width="3cm", height="1cm"), para("α")),
                             inside(CustomShape(width="3cm", height="1cm"), para("β"))))],
        "α\n\nβ"),

    # tables
    "table between paragraphs": (
        lambda: [para("Πριν"), table([["Όνομα", "Βαθμός"], ["Μαρία", "9"]]), para("Μετά")],
        "Πριν\n\nΌνομα: Μαρία; Βαθμός: 9\n\nΜετά"),
    "header row marked by the file": (lambda: [table(NUMBERS, header_rows=1)], "2023: 120; 2024: 340"),
    "no header row marked": (lambda: [table(NUMBERS)], "2023 | 2024\n120 | 340"),
    "cell with two paragraphs": (
        lambda: [table([["Όνομα", "Σημειώσεις"], ["Μαρία", [OdfP(text="α"), OdfP(text="β")]]])],
        "Όνομα: Μαρία; Σημειώσεις: α / β"),
    "cell with a list": (
        lambda: [table([["Όνομα", "Σημειώσεις"], ["Μαρία", [bullets("α", "β")]]])],
        "Όνομα: Μαρία; Σημειώσεις: α / β"),
    "empty table": (lambda: [table([["", ""], ["", ""]]), para("Κείμενο")], "Κείμενο"),
    "image in a table cell": (
        lambda: [table([["Όνομα", "Φωτογραφία"], ["Μαρία", [para(image(desc="Πορτρέτο"))]]])],
        "Όνομα: Μαρία; Φωτογραφία: [Image: Πορτρέτο]"),
    # a cell value is not a heading, the # marks belong only to blocks
    "heading in a table cell has no #": (
        lambda: [table([["Όνομα", "Ενότητα"], ["Μαρία", [heading(2, "Τίτλος")]]])],
        "Όνομα: Μαρία; Ενότητα: Τίτλος"),

    # more structure
    "heading level 0 is level 1": (lambda: [heading(0, "Μηδέν")], "# Μηδέν"),
    "list header is read like a list item": (
        lambda: [inside(List(), inside(ListHeader(), OdfP(text="Κεφαλίδα λίστας")),
                        inside(ListItem(), OdfP(text="Πρώτο")))],
        "Κεφαλίδα λίστας\n\nΠρώτο"),
    "numbered paragraph outside a list": (
        lambda: [inside(NumberedParagraph(listid="L1"), OdfP(text="Αριθμημένη"))], "Αριθμημένη"),
    "alphabetical index is skipped": (
        lambda: [inside(AlphabeticalIndex(name="Ευρετήριο1"), inside(IndexBody(), OdfP(text="λέξη, 3"))),
                 para("Κείμενο")],
        "Κείμενο"),
    # unlike the other indexes, the bibliography is the only place the full references are written
    "bibliography is kept": (
        lambda: [inside(Bibliography(name="Βιβλιογραφία1"), inside(IndexBody(), OdfP(text="[1] Παπαδάκης, 2020"))),
                 para("Κείμενο")],
        "[1] Παπαδάκης, 2020\n\nΚείμενο"),

    # objects and links around images
    "chart is skipped": (lambda: [para("Πριν"), para(chart()), para("Μετά")], "Πριν\n\nΜετά"),
    "chart alt text is kept like an image": (
        lambda: [para(chart(replacement_title="Εγγραφές ανά έτος"))], "[Image: Εγγραφές ανά έτος]"),
    "image inside a link": (
        lambda: [para("Δες ", inside(DrawA(href="https://www.uoc.gr", type="simple"), image(desc="Λογότυπο")))],
        "[Image: Λογότυπο]\n\nΔες"),
}


# odt files as writer saves them
@cases("elements, expected", ODT_CASES)
def test_read_odt(tmp_path, elements, expected):
    assert read_odf(write_odt(tmp_path / "doc.odt", *elements())) == expected


# a table inside a table cell (common in forms)
def test_read_odt_table_inside_a_table_cell(tmp_path):
    inner = table([["Τηλέφωνο", "Email"], ["2810123456", "maria@uoc.gr"]])
    f = write_odt(tmp_path / "nested.odt", table([["Στοιχεία", [inner]]]))

    text = read_odf(f)

    assert "2810123456" in text
    assert "maria@uoc.gr" in text


# the Title style is a level 1 heading like in docx, also through the styles that are based on it
@pytest.mark.parametrize("style, styles, auto_styles, expected", [
    pytest.param("Title", [Style(name="Title", family="paragraph")], [], "# Τίτλος", id="Title"),
    pytest.param("P1", [Style(name="Title", family="paragraph")],
                 [Style(name="P1", family="paragraph", parentstylename="Title")], "# Τίτλος",
                 id="automatic style based on Title"),
    pytest.param("P1", [Style(name="Title", family="paragraph"),
                        Style(name="Κεφάλαιο", family="paragraph", parentstylename="Title")],
                 [Style(name="P1", family="paragraph", parentstylename="Κεφάλαιο")], "# Τίτλος",
                 id="based on a style based on Title"),
    pytest.param("Subtitle", [Style(name="Subtitle", family="paragraph")], [], "Τίτλος", id="Subtitle is text"),
])
def test_read_odt_title_style(tmp_path, style, styles, auto_styles, expected):
    f = write_odt(tmp_path / "doc.odt", para("Τίτλος", stylename=style), para("Κείμενο"),
                  styles=styles, auto_styles=auto_styles)

    assert read_odf(f) == expected + "\n\nΚείμενο"


# a heading style can say its level with default-outline-level, with its name (Heading_20_N), or both
HEADING_STYLES = {
    "level": lambda n: Style(name=f"Κεφάλαιο_20_{n}", displayname=f"Κεφάλαιο {n}", family="paragraph",
                             defaultoutlinelevel=str(n)),
    "name": lambda n: Style(name=f"Heading_20_{n}", displayname=f"Heading {n}", family="paragraph"),
    "level and name": lambda n: Style(name=f"Heading_20_{n}", displayname=f"Heading {n}", family="paragraph",
                                      defaultoutlinelevel=str(n)),
}


# google docs writes headings as text:p with an automatic style based on the heading style, not as text:h
@pytest.mark.parametrize("kind, automatic, level", [
    pytest.param(kind, automatic, level, id=f"{kind}, {'automatic style' if automatic else 'the style itself'}, {level}")
    for kind, automatic, level in itertools.product(HEADING_STYLES, [False, True], [1, 3])
])
def test_read_odt_heading_style(tmp_path, kind, automatic, level):
    style = HEADING_STYLES[kind](level)
    name = style.getAttribute("name")
    auto_styles = [Style(name="P64", family="paragraph", parentstylename=name)] if automatic else []
    f = write_odt(tmp_path / "doc.odt", para("Μέθοδος", stylename="P64" if automatic else name), para("Κείμενο"),
                  styles=[style], auto_styles=auto_styles)

    assert read_odf(f) == "#" * level + " Μέθοδος\n\nΚείμενο"


# which level wins when a style says more than one thing
@pytest.mark.parametrize("element, styles, expected", [
    pytest.param(lambda: para("Μέθοδος", stylename="Heading"), lambda: [Style(name="Heading", family="paragraph")],
                 "Μέθοδος", id="Heading without a number is text"),
    pytest.param(lambda: para("Μέθοδος", stylename="Heading_20_2_20_old"),
                 lambda: [Style(name="Heading_20_2_20_old", family="paragraph")], "Μέθοδος",
                 id="a name only partly like a heading is text"),
    pytest.param(lambda: para("Μέθοδος", stylename="Heading_20_2"),
                 lambda: [Style(name="Heading_20_2", family="paragraph", defaultoutlinelevel="3")], "### Μέθοδος",
                 id="the written level wins over the name"),
    pytest.param(lambda: para("Μέθοδος", stylename="Κεφάλαιο"),
                 lambda: [HEADING_STYLES["level and name"](2),
                          Style(name="Κεφάλαιο", family="paragraph", parentstylename="Heading_20_2",
                                defaultoutlinelevel="3")],
                 "### Μέθοδος", id="the level of a style wins over its parent's"),
    pytest.param(lambda: para("Μέθοδος", cls=H, outlinelevel=3, stylename="Heading_20_2"),
                 lambda: [HEADING_STYLES["level and name"](2)], "### Μέθοδος",
                 id="the level of text:h wins over its style"),
    pytest.param(lambda: table([["Όνομα", "Ενότητα"], ["Μαρία", [para("Μέθοδος", stylename="Heading_20_2")]]]),
                 lambda: [HEADING_STYLES["level and name"](2)], "Όνομα: Μαρία; Ενότητα: Μέθοδος",
                 id="heading style in a table cell has no #"),
])
def test_read_odt_heading_style_priority(tmp_path, element, styles, expected):
    assert read_odf(write_odt(tmp_path / "doc.odt", element(), styles=styles())) == expected


# a name is unique only inside its family: a text style based on Title with the name of a paragraph style
# (odfpy renames such a style when it saves, so the name is changed in the xml afterwards)
def test_read_odt_text_style_does_not_make_a_title(tmp_path):
    plain = write_odt(tmp_path / "plain.odt", para(Span(stylename="T", text="Μέθοδος"), stylename="P64"),
                      styles=[Style(name="Title", family="paragraph"), Style(name="Κεφάλαιο", family="paragraph")],
                      auto_styles=[Style(name="P64", family="paragraph", parentstylename="Κεφάλαιο"),
                                   Style(name="T", family="text", parentstylename="Title")])
    f = tmp_path / "doc.odt"
    with zipfile.ZipFile(plain) as zin, zipfile.ZipFile(f, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "content.xml":
                assert b'style:name="T"' in data
                data = data.replace(b'"T"', '"Κεφάλαιο"'.encode())
            zout.writestr(item, data)

    assert read_odf(f) == "Μέθοδος"


# page header, footer and document properties are not body text
def test_read_odt_header_footer_and_properties_are_not_text(tmp_path):
    doc = OpenDocumentText()
    layout = PageLayout(name="pm1")
    doc.automaticstyles.addElement(layout)
    page = MasterPage(name="Standard", pagelayoutname=layout)
    page.addElement(inside(Header(), OdfP(text="Πανεπιστήμιο Κρήτης")))
    page.addElement(inside(Footer(), OdfP(text="Σελίδα 1")))
    doc.masterstyles.addElement(page)
    doc.meta.addElement(DcTitle(text="Μυστικός τίτλος"))
    doc.text.addElement(OdfP(text="Κείμενο"))  # pyright: ignore[reportAttributeAccessIssue] (odfpy adds it at runtime)
    f = tmp_path / "doc.odt"
    doc.save(str(f))

    assert read_odf(f) == "Κείμενο"


# some programs put spaces and new lines between the tags of content.xml
def test_read_odt_pretty_printed_xml(tmp_path):
    plain = write_odt(tmp_path / "plain.odt", heading(1, "Εισαγωγή"), para("Κείμενο."),
                      table([["Όνομα", "Βαθμός"], ["Μαρία", "9"]]))
    pretty = tmp_path / "pretty.odt"
    with zipfile.ZipFile(plain) as zin, zipfile.ZipFile(pretty, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "content.xml":
                data = re.sub(rb">\s*<(?!/text:[ph]>)", b">\n   <", data)
            zout.writestr(item, data)

    assert read_odf(pretty) == read_odf(plain) == "# Εισαγωγή\n\nΚείμενο.\n\nΌνομα: Μαρία; Βαθμός: 9"


# a document with nothing in it gives empty text
def test_read_odt_empty_document(tmp_path):
    assert read_odf(write_odt(tmp_path / "empty.odt")) == ""


# a spreadsheet renamed to .odt is not a text document
def test_read_odf_refuses_a_spreadsheet(tmp_path):
    doc = OpenDocumentSpreadsheet()
    doc.spreadsheet.addElement(OdfTable(name="Φύλλο"))  # pyright: ignore[reportAttributeAccessIssue] (odfpy adds it at runtime)
    f = tmp_path / "sheet.odt"
    doc.save(str(f))

    with pytest.raises(ValueError):
        read_odf(f)


# the documents, the presentations and their templates are read by read_odf
@pytest.mark.parametrize("ext", [".odt", ".ott", ".odp", ".otp"])
def test_extensions_are_registered(ext):
    assert PARSERS.get(ext) is read_odf


# odt, its template and an upper case name through parse_file
@pytest.mark.parametrize("name, mimetype", [
    ("doc.odt", None),
    ("template.ott", "application/vnd.oasis.opendocument.text-template"),
    ("REPORT.ODT", None),
])
def test_parse_file_reads_odt(tmp_path, name, mimetype):
    doc = parse_one(tmp_path, name, built(tmp_path, "base.odt", lambda f: make_odt(f, mimetype)))

    assert doc.parse_status == "ok"
    assert doc.content_type == "prose"
    assert doc.raw_text == EXPECTED_DOCX


@pytest.mark.parametrize("make", [
    pytest.param(lambda tmp_path: b"this is not a zip file", id="not a zip"),
    pytest.param(docx_bytes, id="a docx renamed to odt"),
    pytest.param(zip_without_content, id="zip without content.xml"),
])
def test_parse_file_marks_a_broken_odt_as_failed(tmp_path, make):
    doc = parse_one(tmp_path, "broken.odt", make(tmp_path))

    assert doc.parse_status == "failed"
    assert doc.content_type == "prose"


# an odt with no text is empty, not failed
def test_parse_file_odt_without_text_is_empty(tmp_path):
    data = built(tmp_path, "base.odt", lambda f: write_odt(f, para(), para("   "), para(image())))

    assert parse_one(tmp_path, "doc.odt", data).parse_status == "empty"
