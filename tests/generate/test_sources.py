"""build_sources: from the chunks that the search found to the numbered sources that the LLM reads.

build_sources(hits, chunks, texts, config, modified=None) -> [Source]
    hits    best first, as the retriever gives them
    chunks  chunk_id -> Chunk
    texts   file_path -> the whole text of the file
    config  margin and whole_file are for widen, max_chars is the limit for all the sources together
    modified  file_path -> when the file was last changed (seconds); a file that is not there gets None

Every chunk gets a place first, and only then the space that is left goes to the text around them, best first.
"""
import random
from pathlib import Path

import pytest

from helpers.cases import cases
from rag_fs.config import Config, ContextConfig, load_config
from rag_fs.generate.context import build_sources
from rag_fs.models import Chunk, Hit

ROWS = "".join(f"row {i:02d}\n" for i in range(50))  # 50 lines, 7 characters each


# the chunks are given as (path, start, end), best first
def sources_of(places, texts, margin=0, whole_file=0, max_chars=10_000, **more):
    texts = {Path(path): text for path, text in texts.items()}
    chunks = {}
    for path, start, end in places:
        chunk_id = f"{path}#{start}-{end}"
        chunks[chunk_id] = Chunk(chunk_id, Path(path), start, end, texts[Path(path)][start:end], "", "prose", "naive")
    hits = [Hit(chunk_id, chunk.file_path, 1.0) for chunk_id, chunk in chunks.items()]
    return build_sources(hits, chunks, texts, ContextConfig(margin=margin, whole_file=whole_file, max_chars=max_chars), **more)


def places_of(sources):
    return [(source.file_path.name, source.char_start, source.char_end) for source in sources]


# ---------- the simple cases ----------

def test_no_results_no_sources():
    assert sources_of([], {}) == []


def test_source_has_everything_the_answer_needs():
    source, = sources_of([("notes/a.txt", 7, 13)], {"notes/a.txt": ROWS})
    assert (source.number, source.file_path, source.char_start, source.char_end) == (1, Path("notes/a.txt"), 7, 13)
    assert source.text == "row 01"


def test_small_file_is_given_whole():
    source, = sources_of([("a.txt", 0, 5)], {"a.txt": "hello world"}, whole_file=11)
    assert source.text == "hello world"


def test_big_file_gives_the_lines_around_the_chunk():
    source, = sources_of([("a.txt", 70, 76)], {"a.txt": ROWS}, margin=5)
    assert source.text == "row 09\nrow 10\nrow 11"


def test_sources_are_numbered_from_the_best():
    texts = {"b.txt": "bbb", "a.txt": "aaa", "c.txt": "ccc"}
    sources = sources_of([("b.txt", 0, 3), ("a.txt", 0, 3), ("c.txt", 0, 3)], texts)
    assert [(source.number, source.text) for source in sources] == [(1, "bbb"), (2, "aaa"), (3, "ccc")]


# ---------- when each file was changed ----------

def test_each_source_has_the_time_of_its_own_file():
    texts = {"b.txt": "bbb", "a.txt": "aaa", "c.txt": "ccc"}
    modified = {Path("a.txt"): 100.5, Path("b.txt"): 200.0, Path("other.txt"): 300.0}
    sources = sources_of([("b.txt", 0, 3), ("a.txt", 0, 3), ("c.txt", 0, 3)], texts, modified=modified)
    assert [(source.file_path.name, source.last_modified) for source in sources] == [("b.txt", 200.0), ("a.txt", 100.5), ("c.txt", None)]


def test_two_sources_of_one_file_have_the_same_time():
    sources = sources_of([("a.txt", 0, 6), ("a.txt", 280, 286)], {"a.txt": ROWS}, modified={Path("a.txt"): 100.5})
    assert [source.last_modified for source in sources] == [100.5, 100.5]


def test_times_are_not_required():
    source, = sources_of([("a.txt", 0, 3)], {"a.txt": "aaa"})
    assert source.last_modified is None


# ---------- chunks of the same file ----------

def test_neighbours_become_one_source_in_the_best_place():
    places = [("a.txt", 70, 76), ("b.txt", 0, 3), ("a.txt", 77, 83)]
    sources = sources_of(places, {"a.txt": ROWS, "b.txt": "bbb"}, margin=5)
    assert places_of(sources) == [("a.txt", 63, 90), ("b.txt", 0, 3)]
    assert [source.number for source in sources] == [1, 2]


def test_far_chunks_of_the_same_file_stay_apart():
    sources = sources_of([("a.txt", 280, 286), ("a.txt", 0, 6)], {"a.txt": ROWS}, margin=5)
    assert places_of(sources) == [("a.txt", 273, 293), ("a.txt", 0, 13)]


def test_two_chunks_of_a_small_file_give_it_once():
    assert places_of(sources_of([("a.txt", 4, 6), ("a.txt", 0, 2)], {"a.txt": "ab cdef"}, whole_file=100)) == [("a.txt", 0, 7)]


def test_same_places_in_different_files_are_not_joined():
    assert len(sources_of([("a.txt", 0, 6), ("b.txt", 0, 6)], {"a.txt": "first!", "b.txt": "second"})) == 2


# ---------- copies of a file ----------

def test_copy_of_the_same_text_is_given_once():
    texts = {"a.txt": ROWS, "copy of a.txt": ROWS, "b.txt": "bbb"}
    sources = sources_of([("a.txt", 0, 6), ("copy of a.txt", 0, 6), ("b.txt", 0, 3)], texts)
    assert places_of(sources) == [("a.txt", 0, 6), ("b.txt", 0, 3)]


def test_same_small_chunk_in_different_files_is_not_a_copy():
    # a title like "Results" is in many files, the text under it is what matters
    texts = {"a.md": "Results\nwe won 3-1", "b.md": "Results\nwe lost 0-2"}
    sources = sources_of([("a.md", 0, 7), ("b.md", 0, 7)], texts, whole_file=100)
    assert [source.text for source in sources] == ["Results\nwe won 3-1", "Results\nwe lost 0-2"]


def test_two_chunks_of_a_small_file_when_the_whole_file_does_not_fit():
    sources = sources_of([("a.txt", 0, 6), ("a.txt", 280, 286)], {"a.txt": ROWS}, whole_file=1000, max_chars=100)
    assert places_of(sources) == [("a.txt", 0, 6), ("a.txt", 280, 286)]


def test_files_without_text_are_not_copies_of_each_other():
    # they were found by their name, and the name is what the LLM will read
    sources = sources_of([("cat.jpg", 0, 0), ("dog.jpg", 0, 0)], {"cat.jpg": "", "dog.jpg": ""})
    assert places_of(sources) == [("cat.jpg", 0, 0), ("dog.jpg", 0, 0)]


# ---------- the limit for all the sources together ----------

TWO = [("a.txt", 70, 76), ("b.txt", 70, 76)]  # 6 characters each, 20 with margin 5
TWO_TEXTS = {"a.txt": ROWS, "b.txt": ROWS.replace("row", "ROW")}


@cases("max_chars, expected", {
    "everything fits exactly": (40, [20, 20]),
    "one less, the best keeps the text around it": (39, [20, 6]),
    "just enough for the best": (26, [20, 6]),
    "no space for any text around": (25, [6, 6]),
    "only the chunks": (12, [6, 6]),
    "only the best chunk": (11, [6]),
})
def test_text_around_is_dropped_before_the_chunks(max_chars, expected):
    sources = sources_of(TWO, TWO_TEXTS, margin=5, max_chars=max_chars)
    assert [len(source.text) for source in sources] == expected


def test_second_gets_the_space_that_the_best_cannot_use():
    texts = {"a.txt": ROWS, "b.txt": "x\nbbb\ny"}
    sources = sources_of([("a.txt", 70, 76), ("b.txt", 2, 5)], texts, margin=5, max_chars=13)
    assert [source.text for source in sources] == ["row 10", "x\nbbb\ny"]


def test_chunk_that_does_not_fit_is_skipped_but_not_the_next_one():
    texts = {"a.txt": "a" * 50, "b.txt": "b" * 80, "c.txt": "c" * 40}
    sources = sources_of([("a.txt", 0, 50), ("b.txt", 0, 80), ("c.txt", 0, 40)], texts, max_chars=100)
    assert [(source.number, source.text[0]) for source in sources] == [(1, "a"), (2, "c")]


def test_best_chunk_is_cut_when_it_is_too_long():
    sources = sources_of([("a.txt", 10, 90), ("b.txt", 0, 5)], {"a.txt": "a" * 100, "b.txt": "bbbbb"}, max_chars=30)
    assert places_of(sources) == [("a.txt", 10, 40)]


def test_text_that_two_chunks_share_counts_once():
    sources = sources_of([("a.txt", 0, 60), ("a.txt", 40, 100)], {"a.txt": ROWS}, max_chars=100)
    assert places_of(sources) == [("a.txt", 0, 100)]


# ---------- the texts changed after the chunks were made ----------

@cases("chunk_text, texts", {
    "the text is different": ("old", {Path("a.txt"): "new text"}),
    "the text is shorter": ("old", {Path("a.txt"): "ol"}),
    "the file is gone": ("old", {}),
})
def test_old_chunks_are_refused(chunk_text, texts):
    chunk = Chunk("a#0-3", Path("a.txt"), 0, 3, chunk_text, "", "prose", "naive")
    with pytest.raises(ValueError, match="run chunk again"):
        build_sources([Hit("a#0-3", Path("a.txt"), 1.0)], {"a#0-3": chunk}, texts, ContextConfig())


# ---------- rules that hold for every search ----------

def test_rules_on_random_searches():
    rng = random.Random(14)
    for _ in range(1500):
        texts = {f"{name}.txt": "".join(rng.choice("abγδ \n") for _ in range(rng.randrange(1, 150))) for name in "xyz"}
        places = []
        for _ in range(rng.randrange(1, 7)):
            path = rng.choice(list(texts))
            start = rng.randrange(len(texts[path]))
            places.append((path, start, rng.randrange(start + 1, len(texts[path]) + 1)))
        max_chars = rng.randrange(1, 300)
        sources = sources_of(places, texts, rng.randrange(20), rng.randrange(80), max_chars)
        assert sum(len(source.text) for source in sources) <= max_chars
        assert [source.number for source in sources] == list(range(1, len(sources) + 1))
        for source in sources:
            assert source.text == texts[source.file_path.name][source.char_start:source.char_end]
        path, start, end = places[0]  # the best is always in the first source, from its start
        assert sources[0].file_path == Path(path)
        assert sources[0].char_start <= start and sources[0].char_end >= min(end, start + max_chars)
        for a in sources:  # nothing is read twice
            for b in sources:
                assert a is b or a.file_path != b.file_path or a.char_end < b.char_start or b.char_end < a.char_start


# ---------- the settings ----------

def test_settings_from_yaml(tmp_path):
    yaml_file = tmp_path / "my.yaml"
    yaml_file.write_text("context:\n  margin: 0\n  max_chars: 5000\n", encoding="utf-8")
    assert load_config(yaml_file).context == ContextConfig(margin=0, max_chars=5000)
    assert load_config(yaml_file).context.whole_file == Config().context.whole_file


@pytest.mark.parametrize("wrong", [{"margin": -1}, {"whole_file": -1}, {"max_chars": 0}, {"margin": 1.5},
                                   {"max_chars": "many"}, {"whole_file": True}, {"margin": None}], ids=str)
def test_wrong_settings_are_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        ContextConfig(**wrong)


def test_memory_settings():
    assert (ContextConfig().history, ContextConfig().history_chars) == (2, 1000)
    assert ContextConfig(history=0).history == 0


@pytest.mark.parametrize("wrong", [{"history": -1}, {"history": 1.5}, {"history": True}, {"history": "2"},
                                   {"history_chars": 0}, {"history_chars": None}], ids=str)
def test_wrong_memory_settings_are_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        ContextConfig(**wrong)
