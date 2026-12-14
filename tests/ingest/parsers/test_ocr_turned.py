# scanned pages that are upside down or a little turned
import numpy
import pytesseract
import pytest
from PIL import Image

from helpers.cases import cases
from helpers.ocr import picture
from helpers.parsing import parse_picture
from rag_fs.config import OCRConfig
from rag_fs.ingest.parsers import ocr as ocr_module
from rag_fs.ingest.parsers.ocr import ocr_image

TURNED = "<p>Η εργασία του μαθήματος παραδίδεται στις 12 Μαρτίου.</p><p>The report is uploaded to the system.</p>"


# a page turned on its side or upside down is read like the straight page
@pytest.mark.parametrize("angle", [90, 180, 270])
def test_ocr_image_reads_a_turned_page(angle):
    image = picture(TURNED, height=400)
    text, confidence = ocr_image(image.rotate(angle, expand=True), OCRConfig())
    assert (text, confidence) == ocr_image(image, OCRConfig())


# an upside down scan in the corpus gets its text
def test_parse_file_reads_an_upside_down_image(tmp_path):
    text = "Το εργαστήριο του μαθήματος είναι σε Java."
    doc = parse_picture(tmp_path, "lab.png", picture(text).rotate(180))
    assert (doc.parse_status, doc.raw_text) == ("ocr", text)


# a stand-in for tesseract: one word per call, from the list, and the pictures it was given
@pytest.fixture
def fake_tesseract(monkeypatch):
    seen = {"answers": [], "images": []}

    def read(image, *args, **kwargs):
        seen["images"].append(image)
        word, conf = seen["answers"][len(seen["images"]) - 1]
        return {"text": [word], "conf": [conf], "block_num": [1], "par_num": [1], "line_num": [1]}

    monkeypatch.setattr(pytesseract, "image_to_data", read)
    return seen


# (answers of tesseract, min_confidence, result, calls)
TURN_CASES = {
    "confident page is read once": ([("Ευθεία", 90)], 60, ("Ευθεία", 90.0), 1),
    "confidence at the limit is read once": ([("Ευθεία", 60)], 60, ("Ευθεία", 60.0), 1),
    "low confidence tries the turned page": ([("Λάθος", 59), ("Ευθεία", 90)], 60, ("Ευθεία", 90.0), 2),
    "turned page is worse": ([("Λάθος", 50), ("Χειρότερο", 40)], 60, ("Λάθος", 50.0), 2),
    "turned page is as good": ([("Ευθεία", 50), ("Ανάποδα", 50)], 60, ("Ευθεία", 50.0), 2),
    "limit from the config": ([("Λάθος", 90), ("Ευθεία", 95)], 92, ("Ευθεία", 95.0), 2),
}


# a page is turned only when tesseract is not confident, and the better of the two readings is kept
@cases("answers, limit, expected, calls", TURN_CASES)
def test_ocr_image_turns_only_unsure_pages(fake_tesseract, answers, limit, expected, calls):
    fake_tesseract["answers"] = answers
    assert ocr_image(picture(""), OCRConfig(min_confidence=limit)) == expected
    assert len(fake_tesseract["images"]) == calls


# the second try is the picture upside down: tesseract reads pages on their side by itself only one way,
# and upside down makes the other side that way
def test_ocr_image_second_try_is_upside_down(fake_tesseract):
    fake_tesseract["answers"] = [("Λάθος", 30), ("Ευθεία", 90)]
    image = picture("Σελίδα")
    ocr_image(image, OCRConfig())
    assert fake_tesseract["images"][1].tobytes() == image.rotate(180).tobytes()


# L56: a photo of a page that is turned a little is made straight before the OCR
def lines_picture(width=1200, height=900):
    image = Image.new("RGB", (width, height), "white")
    pixels = numpy.asarray(image).copy()
    for top in range(80, height - 80, 60):  # lines of "text": rows of dark marks with gaps
        for left in range(100, width - 100, 40):
            pixels[top:top + 18, left:left + 28] = 0
    return Image.fromarray(pixels)


@pytest.mark.parametrize("turn", [0, 3, -4, 1.5])
def test_skew_angle(turn):
    turned = lines_picture().rotate(turn, expand=True, fillcolor="white")
    assert abs(ocr_module.skew_angle(turned) + turn) <= 0.5


# a stand-in for parse_ocr_image: answers from the list, and the pictures it was given
@pytest.fixture
def fake_reading(monkeypatch):
    seen = {"answers": [], "images": []}

    def read(image, ocr):
        seen["images"].append(image)
        return seen["answers"][len(seen["images"]) - 1]

    monkeypatch.setattr(ocr_module, "parse_ocr_image", read)
    return seen


# the turn is only a second reading; screenshots have straight text and the
# turn made them worse, so the straight picture is read first and the turn is kept only when tesseract is more sure
# (answers for the picture as it is and for the turned one, result, calls)
LEAN_CASES = {
    "the turn is more sure": ([("ίσιο", 70.0), ("γερτό", 95.0)], ("γερτό", 95.0), 2),
    "the turn is less sure": ([("ίσιο", 90.0), ("γερτό", 50.0)], ("ίσιο", 90.0), 2),
    "as sure keeps the picture as it is": ([("ίσιο", 80.0), ("γερτό", 80.0)], ("ίσιο", 80.0), 2),
    "both unsure tries upside down": ([("ίσιο", 40.0), ("γερτό", 50.0), ("ανάποδα", 55.0)], ("ανάποδα", 55.0), 3),
}


@cases("answers, expected, calls", LEAN_CASES)
def test_ocr_image_keeps_the_surer_of_straight_and_turned(fake_reading, answers, expected, calls):
    leaning = lines_picture().rotate(3, expand=True, fillcolor="white")
    fake_reading["answers"] = answers
    assert ocr_module.ocr_image(leaning, OCRConfig()) == expected
    images = fake_reading["images"]
    assert len(images) == calls
    assert images[0] is leaning
    assert abs(ocr_module.skew_angle(images[1])) <= 0.5


def test_ocr_image_turns_upside_down_the_surer_picture(fake_reading):
    leaning = lines_picture().rotate(3, expand=True, fillcolor="white")
    fake_reading["answers"] = [("ίσιο", 40.0), ("γερτό", 50.0), ("ανάποδα", 30.0)]
    assert ocr_module.ocr_image(leaning, OCRConfig()) == ("γερτό", 50.0)
    assert fake_reading["images"][2].tobytes() == ocr_module.straighten(leaning).rotate(180).tobytes()


def test_ocr_image_reads_a_straight_picture_once(fake_reading):
    fake_reading["answers"] = [("ίσιο", 90.0)]
    assert ocr_module.ocr_image(lines_picture(), OCRConfig()) == ("ίσιο", 90.0)
    assert len(fake_reading["images"]) == 1
