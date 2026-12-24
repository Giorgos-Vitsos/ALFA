# reading pictures with OCR: the text, the languages, which pictures are read and what is kept
import os
import subprocess
import sys
from pathlib import Path

import numpy
import pytesseract
import pytest
from PIL import Image

from helpers.cases import cases
from helpers.ocr import picture, SENTENCE
from helpers.parsing import parse_one, parse_picture
from rag_fs.config import CorpusConfig, OCRConfig
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.parsers import ocr as ocr_module, parse_file
from rag_fs.ingest.parsers.ocr import check_ocr, ocr_image, read_image


# the models installed with tesseract sometimes lose an accent, so the tests that want the exact text use the best ones
BEST = OCRConfig(tessdata_dir="~/.local/share/tessdata_best")
needs_best = pytest.mark.skipif(not Path(BEST.tessdata_dir).expanduser().is_dir(), reason="the best models are not downloaded")

# (text written on the picture, text that comes out)
READ_CASES = {
    "english": ("The deadline is strict.", "The deadline is strict."),
    "greek with accents": ("Οι εργασίες παραδίδονται στις 12 Μαρτίου.", "Οι εργασίες παραδίδονται στις 12 Μαρτίου."),
    "greek and english in one line": ("Οι ασκήσεις του εργαστηρίου είναι σε Java.", "Οι ασκήσεις του εργαστηρίου είναι σε Java."),
    "lines of a paragraph": ("Πρώτη σειρά<br>δεύτερη σειρά", "Πρώτη σειρά\nδεύτερη σειρά"),
    "two paragraphs": ("<p>Πρώτη παράγραφος</p><p style='margin-top:60px'>Δεύτερη παράγραφος</p>",
                       "Πρώτη παράγραφος\n\nΔεύτερη παράγραφος"),
}


# the text of the picture comes out with its lines and paragraphs, the same every time
@needs_best
@cases("html, expected", READ_CASES)
def test_ocr_image_reads_the_text(html, expected):
    image = picture(html)
    text, confidence = ocr_image(image, BEST)
    assert text == expected
    assert confidence >= 80
    assert ocr_image(image, BEST) == (text, confidence)


# a picture with nothing on it gives no text and no confidence
def test_ocr_image_of_a_blank_picture():
    assert ocr_image(picture(""), OCRConfig()) == ("", 0.0)


# the languages come from the config: without Greek the Greek words are lost
def test_ocr_image_uses_the_languages_of_the_config():
    text, _ = ocr_image(picture("Οι εργασίες παραδίδονται"), OCRConfig(languages=["eng"]))
    assert "εργασίες" not in text


# the models of the system (empty tessdata_dir) read the text too
def test_ocr_image_with_the_system_models():
    text, _ = ocr_image(picture("The deadline is strict."), OCRConfig(tessdata_dir=""))
    assert text == "The deadline is strict."


# the models come from the folder of the config: a folder without models cannot read
def test_ocr_image_uses_the_folder_of_the_config(tmp_path):
    with pytest.raises(pytesseract.TesseractError):
        ocr_image(picture("The deadline is strict."), OCRConfig(tessdata_dir=str(tmp_path)))


# tesseract can give a box with only a space and a good confidence: it is not a word
def test_ocr_image_skips_boxes_without_text(monkeypatch):
    boxes = {"text": ["", " ", "Λέξη"], "conf": [-1, 95, 90], "block_num": [1, 1, 1], "par_num": [1, 1, 1], "line_num": [1, 1, 1]}
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *args, **kwargs: boxes)
    assert ocr_image(picture(""), OCRConfig()) == ("Λέξη", 90.0)


# the default config and the system models are ready to use
@pytest.mark.parametrize("folder", [pytest.param(BEST.tessdata_dir, marks=needs_best, id="best models"), pytest.param("", id="system models")])
def test_check_ocr_accepts_installed_languages(folder):
    check_ocr(OCRConfig(tessdata_dir=folder))


# a language or a folder that is not there stops before any file is read, and the message names it
@pytest.mark.parametrize("settings, named", [
    pytest.param(lambda folder: dict(languages=["ell", "xyz"]), "xyz", id="missing language"),
    pytest.param(lambda folder: dict(tessdata_dir="~/no/such/folder"), "no/such/folder", id="missing folder"),
    pytest.param(lambda folder: dict(languages=[]), "language", id="no language"),
    pytest.param(lambda folder: dict(tessdata_dir=str(folder)), "ell|language", id="folder without models"),
])
def test_check_ocr_rejects(tmp_path, settings, named):
    with pytest.raises(ValueError, match=named):
        check_ocr(OCRConfig(**settings(tmp_path)))


# a quick stand-in for tesseract: it reads SENTENCE only from dark text on a white RGB picture, and keeps what it got
@pytest.fixture
def fake_ocr(monkeypatch):
    calls = []

    def read(image, ocr):
        calls.append((image, ocr))
        pixels = numpy.array(image.convert("L"))
        dark, white = (pixels < 160).mean(), (pixels > 200).mean()
        readable = image.mode == "RGB" and 0 < dark < 0.5 and white > 0.5
        return (SENTENCE, 95.0) if readable else ("", 0.0)

    monkeypatch.setattr(ocr_module, "ocr_image", read)
    return calls


# a real picture file goes through the real OCR, and the µ that the ell model writes for μ is turned back (D69)
def test_parse_file_reads_an_image(tmp_path):
    text = "Το εργαστήριο του μαθήματος είναι σε Java."
    doc = parse_picture(tmp_path, "lab.png", picture(text))
    assert (doc.parse_status, doc.content_type, doc.raw_text) == ("ocr", "prose", text)


# every image format opens and gets the status ocr
@pytest.mark.parametrize("name", ["page.png", "page.jpg", "page.jpeg", "page.bmp", "page.gif", "page.webp", "page.tif",
                                  "page.tiff", "PAGE.PNG"])
def test_parse_file_reads_image_files(tmp_path, fake_ocr, name):
    doc = parse_picture(tmp_path, name, picture(SENTENCE))
    assert (doc.parse_status, doc.content_type, doc.raw_text) == ("ocr", "prose", SENTENCE)


# the OCR settings given to parse_file reach the OCR
def test_parse_file_passes_the_ocr_config(tmp_path, fake_ocr):
    parse_picture(tmp_path, "page.png", picture(SENTENCE), OCRConfig(languages=["eng"]))
    assert [ocr.languages for _, ocr in fake_ocr] == [["eng"]]


# a broken image file is failed, like any broken file
def test_parse_file_broken_image_is_failed(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really")
    assert parse_file(scan(CorpusConfig(roots=[root])).files[0]).parse_status == "failed"


# (what ocr_image gives, settings, status after parse_file)
FILTER_CASES = {
    "good text": (("Μια πρόταση με αρκετό κείμενο", 90.0), {}, "ocr"),
    "confidence below the limit": (("Μια πρόταση με αρκετό κείμενο", 59.9), {}, "empty"),
    "confidence at the limit is kept": (("Μια πρόταση με αρκετό κείμενο", 60.0), {}, "ocr"),
    "too few characters": (("ΟΚ", 95.0), {}, "empty"),
    "exactly min_chars is kept": (("α" * 20, 95.0), {}, "ocr"),
    "one less than min_chars": (("α" * 19, 95.0), {}, "empty"),
    "spaces do not count as characters": (("α" * 19 + "     ", 95.0), {}, "empty"),
    "limits come from the config": (("ΟΚ", 40.0), {"min_confidence": 30, "min_chars": 2}, "ocr"),
}


# the D30 quality limits decide if the text is kept
@cases("result, settings, status", FILTER_CASES)
def test_parse_file_quality_limits(tmp_path, monkeypatch, result, settings, status):
    monkeypatch.setattr(ocr_module, "ocr_image", lambda image, ocr: result)
    doc = parse_picture(tmp_path, "page.png", picture(SENTENCE), OCRConfig(**settings))
    assert doc.parse_status == status


# small pictures (icons, logos) are not even sent to OCR
@pytest.mark.parametrize("size, settings, status", [
    pytest.param((299, 1000), {}, "empty", id="short side under 300"),
    pytest.param((1000, 299), {}, "empty", id="other side under 300"),
    pytest.param((300, 300), {}, "ocr", id="exactly 300"),
    pytest.param((120, 120), {"min_image_size": 100}, "ocr", id="limit from the config"),
])
def test_parse_file_small_pictures(tmp_path, monkeypatch, size, settings, status):
    monkeypatch.setattr(ocr_module, "ocr_image", lambda image, ocr: ("Μια πρόταση με αρκετό κείμενο", 90.0))
    doc = parse_picture(tmp_path, "icon.png", Image.new("RGB", size, "white"), OCRConfig(**settings))
    assert doc.parse_status == status


# read_image says if text from OCR was kept: a small picture is not read at all
def test_read_image_says_if_ocr_was_kept(tmp_path, fake_ocr):
    big, small = tmp_path / "big.png", tmp_path / "small.png"
    picture(SENTENCE).save(big)
    Image.new("RGB", (50, 50), "white").save(small)
    assert read_image(big, OCRConfig()) == (SENTENCE, True)
    assert read_image(small, OCRConfig()) == ("", False)


# black text on a see-through background: without a white background it is black on black
def transparent():
    text = picture(SENTENCE, mode="L")
    image = Image.new("RGBA", text.size, (0, 0, 0, 0))
    image.putalpha(text.point(lambda v: 255 - v))
    return image


# grey text (100 of 255) in 16 bits: cut to 8 bits instead of scaled, it turns white and is lost
def grey_16bit():
    grey = numpy.array(picture(SENTENCE, mode="L"), dtype=numpy.uint16)
    return (255 - (255 - grey) * 155 // 255) * 257


# (picture, how it is saved) for colour modes that tesseract cannot take as they are
MODE_CASES = {
    "transparent background": (transparent, "page.png", {}),
    "palette": (lambda: picture(SENTENCE).convert("P"), "page.png", {}),
    "palette with transparency": (lambda: transparent().convert("P"), "page.png", {"transparency": 0}),
    "cmyk jpeg": (lambda: picture(SENTENCE).convert("CMYK"), "page.jpg", {}),
    "16-bit grey": (lambda: Image.fromarray(grey_16bit()), "page.png", {}),
    "16-bit grey, big endian": (lambda: Image.frombytes("I;16B", picture("").size, grey_16bit().astype(">u2").tobytes()),
                                "page.tif", {}),
    "black and white": (lambda: picture(SENTENCE).convert("1"), "page.png", {}),
}


# every colour mode reaches the OCR as dark text on white
@cases("make, name, save", MODE_CASES)
def test_parse_file_reads_every_colour_mode(tmp_path, fake_ocr, make, name, save):
    assert parse_picture(tmp_path, name, make(), **save).raw_text == SENTENCE


# a phone photo saved sideways with an EXIF note to turn it is read the right way up
def test_parse_file_turns_photos_like_the_exif_says(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: turn 90 degrees clockwise to show
    sideways = picture(SENTENCE).rotate(90, expand=True)
    assert parse_picture(tmp_path, "photo.jpg", sideways, exif=exif).raw_text == SENTENCE


# a scanned tiff keeps every page and skips a small one in the middle, a gif keeps only its first frame
@needs_best
@pytest.mark.parametrize("name, expected", [
    ("scan.tif", "Οι εργασίες της πρώτης σελίδας\n\nΟι ασκήσεις της δεύτερης σελίδας"),
    ("moving.gif", "Οι εργασίες της πρώτης σελίδας"),
])
def test_parse_file_pictures_with_many_frames(tmp_path, name, expected):
    first, second = picture("Οι εργασίες της πρώτης σελίδας"), picture("Οι ασκήσεις της δεύτερης σελίδας")
    frames = [second] if name.endswith(".gif") else [Image.new("RGB", (100, 100), "white"), second]
    assert parse_picture(tmp_path, name, first, BEST, save_all=True, append_images=frames).raw_text == expected


# the Tesseract uses one thread in each process (D67): the same text every time, and many workers do not
# fight over the cores. A value someone has set on purpose is kept
@pytest.mark.parametrize("before, after", [
    pytest.param(None, "1", id="not set"),
    pytest.param("4", "4", id="set by the user")])
def test_tesseract_one_thread(before, after):
    env = {k: v for k, v in os.environ.items() if k != "OMP_THREAD_LIMIT"}
    if before is not None:
        env["OMP_THREAD_LIMIT"] = before
    code = "import os, rag_fs.ingest.parsers.ocr; print(os.environ.get('OMP_THREAD_LIMIT'))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert out == after


# images in the netpbm formats (ppm, pgm, pbm, pnm) are pictures read with OCR, not text made of numbers (D99)
def plain_ppm(img):
    rgb = img.convert("RGB")
    values = " ".join(str(v) for v in rgb.tobytes())
    return f"P3\n{rgb.width} {rgb.height}\n255\n{values}\n".encode("ascii")


@pytest.mark.parametrize("name, make", [
    ("image.ppm", lambda img, f: img.save(f, format="PPM")),
    ("image.pgm", lambda img, f: img.convert("L").save(f, format="PPM")),
    ("image.pbm", lambda img, f: img.convert("1").save(f, format="PPM")),
    ("image.pnm", lambda img, f: img.save(f, format="PPM")),
    ("plain.ppm", lambda img, f: f.write_bytes(plain_ppm(img))),
], ids=["ppm", "pgm", "pbm", "pnm", "ppm written as numbers"])
def test_netpbm_images_are_read_with_ocr(tmp_path, name, make):
    f = tmp_path / ("made" + name[name.index("."):])
    make(picture("The deadline is strict."), f)
    doc = parse_one(tmp_path, name, f.read_bytes())
    assert (doc.parse_status, doc.raw_text) == ("ocr", "The deadline is strict.")


# ---------- pages that are upside down or a little turned ----------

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
