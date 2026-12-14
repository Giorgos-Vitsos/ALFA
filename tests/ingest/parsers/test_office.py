# docx, pptx, xlsx, rtf and their variants: the whole text, broken and empty files
import zipfile

import docx
import pptx
import pytest
from PIL import Image
from pptx.util import Inches as PptxInches

from helpers.office import (
    EXPECTED_DOCX, EXPECTED_PPTX, EXPECTED_RTF, EXPECTED_XLS, LAYOUT_BLANK, RTF_GREEK_CP1253, make_docx, make_pptx,
    set_alt_text,
)
from helpers.parsing import FIXTURES, built, parse_one
from rag_fs.ingest.parsers import PARSERS
from rag_fs.ingest.parsers.office import (
    format_shape, heading_level, read_docx, read_pptx, read_slide_variants, read_word_variants,
)
from rag_fs.ingest.parsers.rtf import read_rtf


# word style name to heading level (0 means not a heading)
@pytest.mark.parametrize("style, level", [
    ("Title", 1), ("Heading 1", 1), ("Heading 2", 2), ("Heading 4", 4), ("Heading 9", 9),
    ("Normal", 0), ("Caption", 0), ("Heading", 0), ("Heading Char", 0),
])
def test_heading_level(style, level):
    assert heading_level(style) == level


# not imported from office.py, so a typo there is caught
DOCX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
PPTX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"
VARIANT_CONTENT_TYPES = {
    ".docm": "application/vnd.ms-word.document.macroEnabled.main+xml",
    ".dotx": "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
    ".dotm": "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
    ".pptm": "application/vnd.ms-powerpoint.presentation.macroEnabled.main+xml",
    ".potx": "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
    ".potm": "application/vnd.ms-powerpoint.template.macroEnabled.main+xml",
    ".ppsx": "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml",
    ".ppsm": "application/vnd.ms-powerpoint.slideshow.macroEnabled.main+xml",
}
WORD_VARIANTS = [".docm", ".dotx", ".dotm"]
SLIDE_VARIANTS_PPTX_REFUSES = [".potx", ".potm", ".ppsx", ".ppsm"]


# a variant is the same file with another label in [Content_Types].xml
def make_variant(path):
    is_word = path.suffix in WORD_VARIANTS
    base = path.with_name("base" + (".docx" if is_word else ".pptx"))
    (make_docx if is_word else make_pptx)(base)
    main = DOCX_CONTENT_TYPE if is_word else PPTX_CONTENT_TYPE
    with zipfile.ZipFile(base) as src, zipfile.ZipFile(path, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(main.encode(), VARIANT_CONTENT_TYPES[path.suffix].encode())
            dst.writestr(item, data)
    base.unlink()


# (extension, maker, reader, expected text)
READERS = [
    (".docx", make_docx, read_docx, EXPECTED_DOCX),
    (".docx", make_docx, read_word_variants, EXPECTED_DOCX),   # also reads a plain docx
    *[(ext, make_variant, read_word_variants, EXPECTED_DOCX) for ext in WORD_VARIANTS],
    (".pptx", make_pptx, read_pptx, EXPECTED_PPTX),
    (".pptm", make_variant, read_pptx, EXPECTED_PPTX),         # python-pptx accepts .pptm itself
    *[(ext, make_variant, read_slide_variants, EXPECTED_PPTX) for ext in SLIDE_VARIANTS_PPTX_REFUSES],
]


# each reader gives exactly the expected text for its file
@pytest.mark.parametrize("ext, make, reader, expected", READERS,
                         ids=[f"{ext}-{reader.__name__}" for ext, _, reader, _ in READERS])
def test_reader_gives_the_expected_text(tmp_path, ext, make, reader, expected):
    f = tmp_path / f"doc{ext}"
    make(f)

    assert reader(f) == expected


# the normal readers refuse the variants
@pytest.mark.parametrize("ext, reader, message", [
    *[(ext, read_docx, "not a Word file") for ext in WORD_VARIANTS],
    *[(ext, read_pptx, "not a PowerPoint file") for ext in SLIDE_VARIANTS_PPTX_REFUSES],
])
def test_main_reader_refuses_the_variants(tmp_path, ext, reader, message):
    f = tmp_path / f"doc{ext}"
    make_variant(f)

    with pytest.raises(ValueError, match=message):
        reader(f)


# the file on disk is not changed
@pytest.mark.parametrize("ext, reader", [(".docm", read_word_variants), (".ppsx", read_slide_variants)])
def test_variant_reader_leaves_the_file_on_disk_unchanged(tmp_path, ext, reader):
    f = tmp_path / f"doc{ext}"
    make_variant(f)
    before = f.read_bytes()

    reader(f)

    assert f.read_bytes() == before


# an empty word or powerpoint file gives empty text
@pytest.mark.parametrize("name, make, reader", [
    ("empty.docx", lambda f: docx.Document().save(str(f)), read_docx),
    ("empty.pptx", lambda f: pptx.Presentation().save(str(f)), read_pptx),
])
def test_empty_document_gives_empty_text(tmp_path, name, make, reader):
    f = tmp_path / name
    make(f)

    assert reader(f) == ""


# a picture gives [Image: alt text]
@pytest.mark.parametrize("alt, expected", [("", []), ("Χάρτης", ["[Image: Χάρτης]"])])
def test_format_shape_picture(tmp_path, alt, expected):
    image = tmp_path / "img.png"
    Image.new("RGB", (60, 30), "white").save(image)
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[LAYOUT_BLANK])
    picture = slide.shapes.add_picture(str(image), PptxInches(0), PptxInches(0))
    set_alt_text(picture, alt)

    assert format_shape(picture) == expected


# (file name, maker, content type, expected text)
DOCUMENTS = [
    ("doc.docx", make_docx, "prose", EXPECTED_DOCX),
    *[(f"doc{ext}", make_variant, "prose", EXPECTED_DOCX) for ext in WORD_VARIANTS],
    ("deck.pptx", make_pptx, "prose", EXPECTED_PPTX),
    *[(f"deck{ext}", make_variant, "prose", EXPECTED_PPTX)
      for ext in [".pptm", *SLIDE_VARIANTS_PPTX_REFUSES]],
    ("doc.rtf", lambda f: f.write_bytes(RTF_GREEK_CP1253.encode("ascii")), "prose", EXPECTED_RTF),
    ("expenses.xls", lambda f: f.write_bytes((FIXTURES / "expenses.xls").read_bytes()), "tabular",
     EXPECTED_XLS),
    ("notes.markdown", lambda f: f.write_bytes("# Σημειώσεις\n\nΚείμενο.".encode()), "prose",
     "# Σημειώσεις\n\nΚείμενο."),
]


# every document format through parse_file
@pytest.mark.parametrize("name, make, content_type, expected", DOCUMENTS, ids=[d[0] for d in DOCUMENTS])
def test_parse_file_reads_the_document(tmp_path, name, make, content_type, expected):
    doc = parse_one(tmp_path, name, built(tmp_path, name, make))

    assert doc.parse_status == "ok"
    assert doc.content_type == content_type
    assert doc.raw_text == expected


ZIP_FORMATS = [".docx", *WORD_VARIANTS, ".pptx", ".pptm", *SLIDE_VARIANTS_PPTX_REFUSES, ".xlsx", ".xls", ".ods"]


# a broken file of any format is failed
@pytest.mark.parametrize("name, data", [
    *[(f"broken{ext}", b"this is not a zip file") for ext in ZIP_FORMATS],
    ("broken.rtf", b"this is not an rtf file"),
    ("empty.rtf", b""),
])
def test_parse_file_marks_a_broken_file_as_failed(tmp_path, name, data):
    doc = parse_one(tmp_path, name, data)

    assert doc.parse_status == "failed"
    assert doc.content_type == ("tabular" if name.endswith((".xlsx", ".xls", ".ods")) else "prose")


# an rtf with no text is empty, not failed
def test_parse_file_valid_but_empty_rtf_is_empty(tmp_path):
    assert parse_one(tmp_path, "doc.rtf", rb"{\rtf1\ansi}").parse_status == "empty"


# each extension points to the right reader in PARSERS
@pytest.mark.parametrize("ext, reader", [
    (".docx", read_docx),
    *[(ext, read_word_variants) for ext in WORD_VARIANTS],
    (".pptx", read_pptx),
    (".pptm", read_pptx),
    *[(ext, read_slide_variants) for ext in SLIDE_VARIANTS_PPTX_REFUSES],
    (".rtf", read_rtf),
])
def test_extension_is_registered(ext, reader):
    assert PARSERS.get(ext) is reader
