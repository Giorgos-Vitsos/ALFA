import pytest

from helpers.ocr import page_text
from helpers.pdf import FOUND
from rag_fs.ingest.parsers import ocr as ocr_module


# a stand-in for OCR that always gives "answer"; a list gives one answer for each page, in order
@pytest.fixture
def ocr_answer(monkeypatch):
    fake = {"answer": FOUND, "calls": []}

    def read(image, ocr):
        fake["calls"].append((image, ocr))
        if isinstance(fake["answer"], list):
            return fake["answer"].pop(0)
        return fake["answer"]

    monkeypatch.setattr(ocr_module, "ocr_image", read)
    return fake


# a stand-in for OCR that answers by page (see grey_page): text for the pages in "good", rubbish for the rest
@pytest.fixture
def ocr_by_page(monkeypatch):
    fake = {"good": set(), "calls": [], "title": ""}

    def read(image, ocr):
        page = (image.getpixel((image.width // 2, image.height // 2))[0] - 20) // 5
        fake["calls"].append(page)
        if page in fake["good"]:
            return fake["title"] + page_text(page), 95.0
        return "χ;ζ ψ%ω", 30.0

    monkeypatch.setattr(ocr_module, "ocr_image", read)
    return fake
