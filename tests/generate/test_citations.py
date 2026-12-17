"""check_citations: which sources the answer cites, and which numbers it cites that are not sources.

The LLM is told to write [1] or [1][3] after every fact. It can still write a number that is not one of the
sources, like [7] when there are 5, and then the user would look for a source that does not exist.

check_citations("Το ρεύμα ήταν 71,2 € [1]. Το νερό 20 € [7].", [1, 2, 3])
    -> Citations(cited=[1], unknown=[7])
"""
from helpers.cases import cases
from rag_fs.generate.citations import Citations, check_citations


@cases("answer, cited", {
    "one": ("Το ρεύμα ήταν 71,2 € [1].", [1]),
    "two together": ("Πλήρωσε 118 € [1][3].", [1, 3]),
    "with a space between": ("Πλήρωσε 118 € [1] [3].", [1, 3]),
    "with a comma": ("Πλήρωσε 118 € [1, 3].", [1, 3]),
    "with a comma, no space": ("Πλήρωσε 118 € [3,1].", [3, 1]),
    "no space before": ("Πλήρωσε 118 €[2].", [2]),
    "at the start of a line": ("[2] γράφει ότι πλήρωσε.", [2]),
    "in a list": ("- ρεύμα 71,2 € [1]\n- νερό 20 € [2]", [1, 2]),
    "in the order of the answer": ("Α [3]. Β [1]. Γ [2].", [3, 1, 2]),
    "same source twice": ("Α [2]. Β [2][1]. Γ [1, 2].", [2, 1]),
    "spaces inside": ("Α [ 2 ].", [2]),
    "a zero before the number": ("Α [02].", [2]),
})
def test_cited_sources(answer, cited):
    assert check_citations(answer, [1, 2, 3]) == Citations(cited=cited, unknown=[])


@cases("answer", {
    "nothing found": "Δεν βρήκα το ρεύμα του Μαρτίου στα αρχεία σου.",
    "empty answer": "",
    "word in brackets": "Το αρχείο [σημειώσεις] δεν λέει κάτι.",
    "link of markdown": "Δες [εδώ](https://example.com).",
    "empty brackets": "Α [].",
    "number with a dot": "Η έκδοση [1.5] δεν υπάρχει.",
    "negative number": "Α [-1].",
    "number and word": "Α [1 σελίδα].",
    "only one bracket": "Α [1 και Β 2].",
})
def test_text_without_citations(answer):
    assert check_citations(answer, [1, 2, 3]) == Citations(cited=[], unknown=[])


@cases("answer, cited, unknown", {
    "number that is not a source": ("Α [1]. Β [7].", [1], [7]),
    "zero": ("Α [0].", [], [0]),
    "one too many": ("Α [4].", [], [4]),
    "year in brackets": ("Η αλλαγή έγινε [2026].", [], [2026]),
    "inside a group": ("Α [1, 9, 2].", [1, 2], [9]),
    "same unknown twice": ("Α [9]. Β [9][8].", [], [9, 8]),
})
def test_numbers_that_are_not_sources(answer, cited, unknown):
    assert check_citations(answer, [1, 2, 3]) == Citations(cited=cited, unknown=unknown)


def test_sources_that_are_not_in_order():
    # the numbers of the sources are not always 1..k, if a source was left out because it was too long
    assert check_citations("Α [1]. Β [4]. Γ [2].", [1, 4, 5]) == Citations(cited=[1, 4], unknown=[2])


def test_no_sources():
    assert check_citations("Α [1].", []) == Citations(cited=[], unknown=[1])


# code from the files is full of brackets that are not citations
@cases("answer, cited", {
    "code in the line": ("Η τιμή είναι `prices[2]` [1].", [1]),
    "block of code": ("Η συνάρτηση [2]:\n```python\nx = items[0]\ny = items[3]\n```\nεπιστρέφει το x.", [2]),
    "block of code without a language": ("```\na[5]\n```\nΑ [1].", [1]),
    "two code pieces in a line": ("`a[4]` και `b[5]` [3].", [3]),
    "block that was cut before its end": ("Α [1].\n```python\nx = a[7]", [1]),
})
def test_brackets_in_code_are_not_citations(answer, cited):
    assert check_citations(answer, [1, 2, 3]) == Citations(cited=cited, unknown=[])


def test_a_lone_backtick_does_not_hide_the_rest():
    answer = "Το σύμβολο ` λέγεται backtick [1].\nΣτο πληκτρολόγιο το ` είναι πάνω αριστερά [2]."
    assert check_citations(answer, [1, 2, 3]) == Citations(cited=[1, 2], unknown=[])
