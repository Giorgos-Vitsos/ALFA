# a long scan is first tried on a sample of 10 pages: when none of them gives text, the rest are not read
# the same for the pages of a pdf and of a tiff
import pytest

from helpers.ocr import grey_page, page_text
from helpers.pdf import LONG_TEXT, scan_pdf
from rag_fs.config import OCRConfig
from rag_fs.ingest.parsers.ocr import ocr_sample, read_image

TITLE = "Αλγόριθμοι και Δομές Δεδομένων"


# --- which pages are in the sample ---

# 30 pages to read: the sample is 10 of them spread from start to end, the rest are the other 20 in order
def test_sample_of_many_pages():
    assert ocr_sample(list(range(30))) == ([0, 3, 6, 9, 12, 15, 18, 21, 24, 27], [i for i in range(30) if i % 3])


# the sample is of page numbers and not of places in the list
def test_sample_gives_page_numbers():
    candidates = [4, 9, 11, 12, 15, 20, 21, 22, 30, 31, 33, 40]
    sample, rest = ocr_sample(candidates)
    assert len(sample) == 10 and len(set(sample)) == 10 and set(sample) <= set(candidates)
    assert sample[0] == 4 and sorted(sample + rest) == candidates and not set(sample) & set(rest)


# 10 pages or fewer: every page is in the sample, once, and nothing is left
@pytest.mark.parametrize("count", [0, 1, 4, 9, 10])
def test_sample_of_few_pages(count):
    assert ocr_sample(list(range(5, 5 + count))) == (list(range(5, 5 + count)), [])


# 11 pages: 10 different pages in the sample, the one left in the rest
def test_sample_of_eleven_pages():
    sample, rest = ocr_sample(list(range(11)))
    assert len(set(sample)) == 10 and len(rest) == 1 and sorted(sample + rest) == list(range(11))


# --- reading with the sample ---

# a pdf of scanned pages; the pages in "skipped" have typed text, so they need no OCR
def grey_pdf(tmp_path, count, skipped):
    return scan_pdf(tmp_path, [[(0.1, 0.3, LONG_TEXT)] if i in skipped else [(0.1, 0.9, grey_page(i))] for i in range(count)])


# a tiff of scanned pages; the pages in "skipped" are too small to read
def grey_tiff(tmp_path, count, skipped):
    frames = [grey_page(i, (100, 100) if i in skipped else (400, 400)) for i in range(count)]
    frames[0].save(tmp_path / "book.tif", save_all=True, append_images=frames[1:], compression="tiff_lzw")
    return read_image(tmp_path / "book.tif", OCRConfig())


# reads a scan of so many pages, gives (text, if OCR was used)
@pytest.fixture(params=[grey_pdf, grey_tiff], ids=["pdf", "tiff"])
def read_scan(request, tmp_path):
    return lambda count, skipped=(): request.param(tmp_path, count, skipped)


# no page of the sample gives text: only the 10 pages of the sample, spread over the scan, are read
def test_stops_when_the_sample_has_no_text(read_scan, ocr_by_page):
    assert read_scan(30) == ("", False)
    calls = ocr_by_page["calls"]
    assert len(calls) == 10 and len(set(calls)) == 10
    assert min(calls) <= 2 and max(calls) >= 27


# a book whose first 10 pages have no text (cover, blank pages) still gets all its text, in order, every page read
# once; with 11 pages, the one that is not in the sample is read too
@pytest.mark.parametrize("count, good", [(30, range(10, 30)), (11, range(11))], ids=["empty first pages", "11 pages"])
def test_reads_all_when_the_sample_has_text(read_scan, ocr_by_page, count, good):
    ocr_by_page["good"] = set(good)
    assert read_scan(count) == ("\n\n".join(page_text(i) for i in good), True)
    assert sorted(ocr_by_page["calls"]) == list(range(count))


# with 10 pages or fewer, every one is read once, in order
@pytest.mark.parametrize("count", [1, 4, 10])
def test_reads_every_page_of_a_short_scan(read_scan, ocr_by_page, count):
    assert read_scan(count) == ("", False)
    assert ocr_by_page["calls"] == list(range(count))


# pages that are not read with OCR are not in the sample
def test_sample_is_only_of_pages_for_ocr(read_scan, ocr_by_page):
    skipped = range(0, 24, 2)
    _, used = read_scan(24, skipped)
    assert used is False
    calls = ocr_by_page["calls"]
    assert len(calls) == 10 and len(set(calls)) == 10 and not set(calls) & set(skipped)


# a title on every page but the cover comes back on the first page that has it, though the sample was read first
def test_title_goes_to_its_first_page(read_scan, ocr_by_page):
    ocr_by_page["good"] = set(range(1, 30))
    ocr_by_page["title"] = f"{TITLE}\n\n"
    text, _ = read_scan(30)
    assert text.startswith(f"{TITLE}\n\n{page_text(1)}")
    assert text.count(TITLE) == 1
