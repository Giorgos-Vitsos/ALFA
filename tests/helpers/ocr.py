# pictures of text, for the tests of OCR
import pymupdf
from PIL import Image

SENTENCE = "Οι εργασίες παραδίδονται στις 12 Μαρτίου."


# a white picture with the html written on it, like a scanned page
def picture(html, width=1000, height=300, mode="RGB"):
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    if html:
        page.insert_htmlbox(pymupdf.Rect(30, 30, width - 30, height - 30), f"<div style='font-size:22px'>{html}</div>")
    pix = page.get_pixmap(dpi=200)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert(mode)


# a scanned page told apart from the others by its grey, so the fake OCR (ocr_by_page) knows which page it reads
def grey_page(page, size=(600, 800)):
    return Image.new("RGB", size, (20 + 5 * page,) * 3)


# the text of that page, with a letter and not a number, so it is not taken for a page number
def page_text(page):
    return f"Το κείμενο της σελίδας {chr(945 + page)} του βιβλίου."
