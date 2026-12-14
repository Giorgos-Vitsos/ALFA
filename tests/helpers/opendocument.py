# the parts of odt and odp files, made the way libreoffice writes them
import io
import zipfile

import docx
from PIL import Image
from odf.dc import Creator, Date as DcDate
from odf.draw import Frame, Image as DrawImage, Object as DrawObject, TextBox
from odf.namespaces import TEXTNS, XMLNS
from odf.office import Annotation, ChangeInfo
from odf.svg import Desc, Title as SvgTitle
from odf.table import Table as OdfTable, TableCell, TableColumn, TableHeaderRows, TableRow
from odf.text import H, P as OdfP, ChangedRegion, List, ListItem, Note, NoteBody, NoteCitation

from helpers.parsing import built


# ---------------- .odt ----------------

# a small png, every test document carries it like libreoffice does
def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (60, 30), "white").save(buffer, "PNG")
    return buffer.getvalue()


PNG = png_bytes()
PICTURE = "Pictures/img.png"


# a paragraph (or heading with cls=H) made of strings and odf elements
def para(*parts, cls=OdfP, **attrs):
    p = cls(**attrs)
    for part in parts:
        if isinstance(part, str):
            p.addText(part)
        else:
            p.addElement(part)
    return p


def heading(level, *parts):
    return para(*parts, cls=H, outlinelevel=level)


# puts the elements inside a parent element
def inside(parent, *children):
    for child in children:
        parent.addElement(child)
    return parent


# an image with its alt text (svg:title and svg:desc, like libreoffice writes them)
def image(title=None, desc=None):
    frame = Frame(width="2cm", height="1cm", anchortype="as-char")
    frame.addElement(DrawImage(href=PICTURE, type="simple", show="embed", actuate="onLoad"))
    if title is not None:
        frame.addElement(SvgTitle(text=title))
    if desc is not None:
        frame.addElement(Desc(text=desc))
    return frame


# a frame with a text box, like insert > text box in writer
def textbox(*paragraphs, anchortype="paragraph"):
    return inside(Frame(width="5cm", height="2cm", anchortype=anchortype), inside(TextBox(), *paragraphs))


# a chart (an object in another file of the zip); libreoffice also saves a picture of it to show
def chart(replacement_title=None):
    frame = inside(Frame(width="5cm", height="3cm", anchortype="paragraph"), DrawObject(href="./Object 1"))
    if replacement_title is not None:
        frame.addElement(DrawImage(href="./ObjectReplacements/Object 1"))
        frame.addElement(SvgTitle(text=replacement_title))
    return frame


# a writer table; a value is a string (one paragraph) or a list of elements for the cell
def table(rows, header_rows=0):
    t = OdfTable(name="Πίνακας1")
    t.addElement(TableColumn(numbercolumnsrepeated=len(rows[0])))
    header = TableHeaderRows()
    if header_rows:
        t.addElement(header)
    for i, row in enumerate(rows):
        tr = TableRow()
        for value in row:
            cell = TableCell(valuetype="string")
            if isinstance(value, str):
                cell.addElement(OdfP(text=value))
            else:
                inside(cell, *value)
            tr.addElement(cell)
        (header if i < header_rows else t).addElement(tr)
    return t


def bullets(*items):
    return inside(List(), *[inside(ListItem(), item if not isinstance(item, str) else OdfP(text=item)) for item in items])


def comment(text):
    return inside(Annotation(), Creator(text="Μαρία"), DcDate(text="2026-01-01T00:00:00"), OdfP(text=text))


def footnote(number, text):
    return inside(Note(id=f"ftn{number}", noteclass="footnote"), NoteCitation(text=number),
                  inside(NoteBody(), OdfP(text=text)))


def change_info():
    return inside(ChangeInfo(), Creator(text="Μαρία"), DcDate(text="2026-01-01T00:00:00"))


# one tracked change; libreoffice writes both ids
def region(change_id, change):
    return inside(ChangedRegion(qattributes={(XMLNS, "id"): change_id, (TEXTNS, "id"): change_id}), change)


# a broken odt is failed, not a crash
def docx_bytes(tmp_path):
    d = docx.Document()
    d.add_paragraph("Κείμενο")
    return built(tmp_path, "base.docx", lambda f: d.save(str(f)))


def zip_without_content(tmp_path):
    f = tmp_path / "base.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("mimetype", "application/vnd.oasis.opendocument.text")
    return f.read_bytes()
