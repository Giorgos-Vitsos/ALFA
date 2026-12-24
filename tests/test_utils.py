# the small functions that more than one module uses
import pytest

from rag_fs.utils import LETTERS, strip_accents


@pytest.mark.parametrize("text, expected", [
    ("Θέρμανση ΐ ΰ Ώ", "Θερμανση ι υ Ω"), ("Café naïve", "Cafe naive"), ("x = 1;\n", "x = 1;\n"), ("", ""),
])
def test_strip_accents(text, expected):
    assert strip_accents(text) == expected and strip_accents(text, "NFD") == expected


# NFKD also opens signs that are two letters in one, NFD leaves them as they are (the text of OCR stays what it was)
def test_strip_accents_forms():
    assert (strip_accents("\ufb01x²"), strip_accents("\ufb01x²", "NFD")) == ("fix2", "\ufb01x²")


def test_letters_are_words_without_digits():
    assert LETTERS.findall("το v2 budget_2024, naïve!") == ["το", "v", "budget", "naïve"]
