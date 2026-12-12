import pymupdf
import pytesseract
import pytest
from PIL import Image

from rag_fs.config import CorpusConfig, OCRConfig, load_config
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.parsers import ocr as ocr_module
from rag_fs.ingest.parsers import parse_file
from rag_fs.ingest.parsers.ocr import check_ocr, run_ocr
from rag_fs.ingest.pipeline import read_files

GOOD = ("Μια πρόταση με αρκετό κείμενο", 90.0)
PAGE = Image.new("RGB", (400, 400), "white")


def scanned_files(folder):
    return scan(CorpusConfig(roots=[folder])).files


@pytest.fixture
def no_tesseract(monkeypatch):  # like a computer without it
    monkeypatch.setattr(pytesseract.pytesseract, "tesseract_cmd", "/nothing/tesseract")


def make_pdf(path, with_text):  # a page that is only a picture, and maybe one with text before it
    doc = pymupdf.open()
    if with_text:
        doc.new_page().insert_text((72, 72), "The first page has normal text that anyone can read.")
    page = doc.new_page()
    picture = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 600, 800))
    picture.clear_with(200)
    page.insert_image(page.rect, pixmap=picture)
    doc.save(path)


# ---------- the setting


def test_default_is_tesseract():
    assert OCRConfig().engine == "tesseract"


@pytest.mark.parametrize("value", ["tesseract", "none"])
def test_good_values(value):
    assert OCRConfig(engine=value).engine == value


@pytest.mark.parametrize("value", ["", "Tesseract", "None", "tesseract ", "paddle", None, False, True, 0, ["tesseract"], []])
def test_bad_values(value):
    with pytest.raises(ValueError, match="engine"):
        OCRConfig(engine=value)


def test_a_bad_value_tells_what_is_allowed():
    with pytest.raises(ValueError, match="tesseract.*none|none.*tesseract"):
        OCRConfig(engine="paddle")


@pytest.mark.parametrize("line, expected", [("none", "none"), ("tesseract", "tesseract"), ('"none"', "none")])
def test_from_yaml(tmp_path, line, expected):
    path = tmp_path / "c.yaml"
    path.write_text(f"ocr:\n  engine: {line}\n", encoding="utf-8")
    assert load_config(path).ocr.engine == expected


@pytest.mark.parametrize("line", ["", "null", "off", "false"])  # yaml gives None or False, we dont guess what the user meant
def test_yaml_values_that_are_not_names(tmp_path, line):
    path = tmp_path / "c.yaml"
    path.write_text(f"ocr:\n  engine: {line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="engine"):
        load_config(path)


# ---------- the check at the start


def test_check_without_ocr_never_asks_tesseract(monkeypatch):
    def asked(*args, **kwargs):
        raise AssertionError("tesseract was asked")

    monkeypatch.setattr(pytesseract, "get_languages", asked)
    check_ocr(OCRConfig(engine="none"))


def test_check_without_ocr_ignores_the_tesseract_settings(no_tesseract):
    check_ocr(OCRConfig(engine="none", languages=[], tessdata_dir="/nothing/here"))


def test_check_tesseract_that_is_not_installed(no_tesseract):
    with pytest.raises(ValueError, match="tesseract"):
        check_ocr(OCRConfig(tessdata_dir=""))


def test_check_still_looks_at_the_languages(monkeypatch):
    monkeypatch.setattr(pytesseract, "get_languages", lambda config="": ["eng"])
    with pytest.raises(ValueError, match="ell"):
        check_ocr(OCRConfig(tessdata_dir=""))


# ---------- reading


def test_without_ocr_no_image_is_read(monkeypatch):
    def read(image, ocr):
        raise AssertionError("the image was read")

    monkeypatch.setattr(ocr_module, "ocr_image", read)
    assert run_ocr(PAGE, OCRConfig(engine="none")) is None


def test_with_tesseract_nothing_changes(monkeypatch):
    monkeypatch.setattr(ocr_module, "ocr_image", lambda image, ocr: GOOD)
    assert run_ocr(PAGE, OCRConfig()) == GOOD[0]


def test_a_picture_without_ocr_is_empty(tmp_path, no_tesseract):
    PAGE.save(tmp_path / "photo.png")
    doc = parse_file(scanned_files(tmp_path)[0], OCRConfig(engine="none"))
    assert (doc.parse_status, doc.raw_text) == ("empty", "")


def test_a_scanned_pdf_without_ocr_is_never_drawn(tmp_path, monkeypatch, no_tesseract):
    make_pdf(tmp_path / "scan.pdf", with_text=False)

    def draw(*args, **kwargs):
        raise AssertionError("the page was drawn for nothing")

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", draw)
    assert parse_file(scanned_files(tmp_path)[0], OCRConfig(engine="none")).parse_status == "empty"  # an error would give failed


def test_a_pdf_without_ocr_keeps_its_own_text(tmp_path, no_tesseract):
    make_pdf(tmp_path / "mixed.pdf", with_text=True)
    doc = parse_file(scanned_files(tmp_path)[0], OCRConfig(engine="none"))
    assert doc.parse_status == "ok"
    assert "normal text that anyone can read" in doc.raw_text


def test_read_files_on_a_computer_without_tesseract(tmp_path, no_tesseract):
    (tmp_path / "a.txt").write_text("some text", encoding="utf-8")
    PAGE.save(tmp_path / "b.png")
    docs = read_files(scanned_files(tmp_path), CorpusConfig(roots=[tmp_path]), OCRConfig(engine="none"), workers=1)
    assert {doc.file_path.name: doc.parse_status for doc in docs} == {"a.txt": "ok", "b.png": "empty"}


def test_read_files_says_that_tesseract_is_missing(tmp_path, no_tesseract):
    (tmp_path / "a.txt").write_text("some text", encoding="utf-8")
    with pytest.raises(ValueError, match="tesseract"):
        read_files(scanned_files(tmp_path), CorpusConfig(roots=[tmp_path]), OCRConfig(tessdata_dir=""), workers=1)
