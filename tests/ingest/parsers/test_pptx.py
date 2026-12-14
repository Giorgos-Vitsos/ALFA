# what only pptx has: hidden slides, fields, alternate content
import copy

import pptx
from docx.oxml import parse_xml
from pptx.oxml import parse_xml as pptx_parse_xml
from pptx.util import Inches as PptxInches

from helpers.office import LAYOUT_BLANK, LAYOUT_TITLE_ONLY
from rag_fs.ingest.parsers.office import read_pptx


# a line break (shift+enter) is a new line, and a slide title is always one line
def test_read_pptx_line_breaks(tmp_path):
    p = pptx.Presentation()
    slide = p.slides.add_slide(p.slide_layouts[LAYOUT_TITLE_ONLY])
    title = slide.shapes.title
    assert title is not None
    title.text = "Γραμμή 1"
    title.text_frame.paragraphs[0].add_line_break()
    title.text_frame.paragraphs[0].add_run().text = "Γραμμή 2"
    title.text_frame.add_paragraph().text = "  "
    title.text_frame.add_paragraph().text = "Γραμμή 3"
    for frame in (slide.shapes.add_textbox(PptxInches(1), PptxInches(3), PptxInches(3), PptxInches(1)).text_frame,
                  slide.notes_slide.notes_text_frame):
        assert frame is not None
        frame.text = "α"
        frame.paragraphs[0].add_line_break()
        frame.paragraphs[0].add_run().text = "β"
    table = slide.shapes.add_table(2, 2, PptxInches(1), PptxInches(5), PptxInches(4), PptxInches(1)).table
    table.cell(0, 0).text, table.cell(0, 1).text, table.cell(1, 0).text = "Όνομα", "Σχόλιο", "Μαρία"
    cell = table.cell(1, 1).text_frame
    cell.text = "α"
    cell.paragraphs[0].add_line_break()
    cell.paragraphs[0].add_run().text = "β"
    f = tmp_path / "breaks.pptx"
    p.save(str(f))

    assert read_pptx(f) == ("# Slide 1: Γραμμή 1 Γραμμή 2 Γραμμή 3\n\nα\nβ\n\n"
                            "Όνομα: Μαρία; Σχόλιο: α / β\n\nNotes: α\nβ")


# a hidden slide is read like the others
def test_read_pptx_hidden_slide(tmp_path):
    p = pptx.Presentation()
    for text in ("Α", "Β"):
        p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK]).shapes.add_textbox(
            PptxInches(1), PptxInches(1), PptxInches(3), PptxInches(1)).text_frame.text = text
    p.slides[1]._element.set("show", "0")
    f = tmp_path / "hidden.pptx"
    p.save(str(f))

    assert read_pptx(f) == "# Slide 1\n\nΑ\n\n# Slide 2\n\nΒ"


# an empty paragraph in a text box or in the notes is dropped, like in odp
def test_read_pptx_empty_paragraphs_are_dropped(tmp_path):
    p = pptx.Presentation()
    frame = p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK]).shapes.add_textbox(
        PptxInches(1), PptxInches(1), PptxInches(4), PptxInches(2)).text_frame
    frame.text = "α"
    frame.add_paragraph().text = "   "
    frame.add_paragraph().text = "β"
    notes = p.slides[0].notes_slide.notes_text_frame
    assert notes is not None
    notes.text = "γ"
    notes.add_paragraph().text = ""
    notes.add_paragraph().text = "δ"
    f = tmp_path / "empty.pptx"
    p.save(str(f))

    assert read_pptx(f) == "# Slide 1\n\nα\nβ\n\nNotes: γ\nδ"


# a field (like the slide number) is text of the paragraph
def test_read_pptx_field_in_a_paragraph(tmp_path):
    p = pptx.Presentation()
    paragraph = p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK]).shapes.add_textbox(
        PptxInches(1), PptxInches(1), PptxInches(4), PptxInches(1)).text_frame.paragraphs[0]
    paragraph.add_run().text = "Διαφάνεια "
    paragraph._p.append(parse_xml(
        '<a:fld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}"'
        ' type="slidenum"><a:t>1</a:t></a:fld>'))
    f = tmp_path / "field.pptx"
    p.save(str(f))

    assert read_pptx(f) == "# Slide 1\n\nΔιαφάνεια 1"


# python-pptx skips shapes inside mc:AlternateContent (newer PowerPoint effects): their text is read once,
# from the first choice, in its place among the other shapes, also inside a group (D114)
def wrap_in_alternate(tree, shape_element):
    mc = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    alternate = pptx_parse_xml(f'<mc:AlternateContent xmlns:mc="{mc}"><mc:Choice Requires="a14" '
                               'xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main"/><mc:Fallback/></mc:AlternateContent>')
    shape_element.addprevious(alternate)
    alternate[1].append(copy.deepcopy(shape_element))
    alternate[0].append(shape_element)


def test_read_pptx_alternate_content(tmp_path):
    p = pptx.Presentation()
    slide = p.slides.add_slide(p.slide_layouts[LAYOUT_BLANK])
    boxes = []
    for text in ("πριν", "μέσα", "μετά"):
        box = slide.shapes.add_textbox(PptxInches(1), PptxInches(1), PptxInches(3), PptxInches(1))
        box.text_frame.text = text
        boxes.append(box)
    group = slide.shapes.add_group_shape()
    inner = group.shapes.add_textbox(PptxInches(1), PptxInches(1), PptxInches(3), PptxInches(1))
    inner.text_frame.text = "ομάδα"
    wrap_in_alternate(slide.shapes._spTree, boxes[1]._element)
    wrap_in_alternate(group.shapes._spTree, inner._element)
    f = tmp_path / "alternate.pptx"
    p.save(str(f))

    assert read_pptx(f) == "# Slide 1\n\nπριν\n\nμέσα\n\nμετά\n\nομάδα"
