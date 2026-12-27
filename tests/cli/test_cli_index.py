# the index command (D132, D134): from saved chunks to a saved index, and what the index answers for a question
import re

import pytest

from helpers.chunks import chunk
from helpers.cli import (
    SAME_WORDS, WORDS, bm25_setup, chunks_file, cli, fails, index_file, load_index, results, run, search,
)
from rag_fs.cli import human_readable_bytes
from rag_fs.config import Config, IndexConfig, load_config
from rag_fs.index.greeklish import expand_query
from rag_fs.index.store import SearchIndex
from rag_fs.index.tokenizer import TokenizerOptions, tokenize

THESIS, CODE, NOTES, MONEY = [c.chunk_id for c in WORDS]


# --- config ---

def test_index_config_defaults():
    assert Config().index == IndexConfig(folder="data/index", query_log="data/queries.txt")


def test_index_config_from_yaml(here):
    yaml_file = here / "exp.yaml"
    yaml_file.write_text("index:\n  folder: other/i\n  query_log: other/q.txt\n")
    assert load_config(yaml_file).index == IndexConfig(folder="other/i", query_log="other/q.txt")
    yaml_file.write_text("seed: 3\n")
    assert load_config(yaml_file).index == IndexConfig()


def test_index_config_typo(here):
    yaml_file = here / "exp.yaml"
    yaml_file.write_text("index:\n  foldr: x\n")
    with pytest.raises(TypeError):
        load_config(yaml_file)


# --- SearchIndex.search: from the words of a question to the chunks ---

QUESTIONS = ["retriever", "ptyxiakh", "πτυχιακι", "retreiver", "budget_2024.xlsx", "the retriever της πτυχιακής", "zzzz", "", "!!"]


@pytest.mark.parametrize("question", QUESTIONS)
def test_search_question(question):
    index = SearchIndex.build(WORDS)
    groups = expand_query(tokenize(question), index.lookup, index.typos)
    assert index.search(question) == index.keyword.search(groups)


@pytest.mark.parametrize("question,first", [("Retriever", CODE), ("ptyxiakh", THESIS), ("πτυχιακι", THESIS),
                                            ("retreiver", CODE), ("BUDGET_2024.xlsx", MONEY)])
def test_search_question_first(question, first):
    assert SearchIndex.build(WORDS).search(question)[0][0] == first


def test_search_question_n():
    index = SearchIndex.build(SAME_WORDS)
    assert len(index.search("same")) == 10
    assert [h[0] for h in index.search("same", n=3)] == ["c00", "c01", "c02"]


# the question is tokenized with the options of the index
def test_search_question_options():
    index = SearchIndex.build(WORDS, options=TokenizerOptions(stop_words=False))
    assert {h[0] for h in index.search("the")} == {CODE, NOTES}
    assert SearchIndex.build(WORDS).search("the") == []


# --- rag-fs index ---

def test_index_saves(here):
    cli("index", bm25_setup(here))
    loaded = load_index(here)
    fresh = SearchIndex.build(WORDS)
    for question in QUESTIONS:
        assert loaded.search(question) == fresh.search(question)


def test_index_prints(here, capsys):
    out = run(capsys, "index", bm25_setup(here)).out
    words = len(SearchIndex.build(WORDS).keyword.vocabulary)
    assert "4 chunks" in out and f"{words} words" in out and "content_aware" in out


# every strategy has its own index, so one never answers for the other
def test_index_one_per_strategy(here, capsys):
    cli("index", bm25_setup(here))
    naive = bm25_setup(here, [chunk("n1", "only kiwi")], strategy="naive", name="naive.yaml")
    cli("index", naive)
    assert index_file(here).is_file() and index_file(here, "naive").is_file()
    capsys.readouterr()
    assert [r[2] for r in results(search(capsys, naive, "kiwi"))] == ["n1"]
    assert results(search(capsys, here / "exp.yaml", "kiwi")) == []


def test_index_again(here, capsys):
    yaml_file = bm25_setup(here)
    cli("index", yaml_file)
    bm25_setup(here, [chunk("new", "kiwi")])
    run(capsys, "index", yaml_file)
    assert [r[2] for r in results(search(capsys, yaml_file, "kiwi"))] == ["new"]
    assert results(search(capsys, yaml_file, "retriever")) == []


def test_index_workers(here, capsys):
    yaml_file = bm25_setup(here)
    yaml_file.write_text(yaml_file.read_text(encoding="utf-8").replace("workers: 1", "workers: 2"), encoding="utf-8")
    run(capsys, "index", yaml_file)
    assert results(search(capsys, yaml_file, "ptyxiakh"))[0][2] == THESIS


def test_index_passes_the_workers(here, monkeypatch):
    yaml_file = bm25_setup(here)
    yaml_file.write_text(yaml_file.read_text(encoding="utf-8").replace("workers: 1", "workers: 7"), encoding="utf-8")
    seen, real = [], SearchIndex.build

    def build(chunks, options=TokenizerOptions(), workers=1):
        seen.append(workers)
        return real(chunks, options)
    monkeypatch.setattr(SearchIndex, "build", build)
    cli("index", yaml_file)
    assert seen == [7]


def test_index_no_chunks(here):
    yaml_file = bm25_setup(here, [])
    cli("index", yaml_file)
    assert index_file(here).is_file()


def test_index_no_chunks_file(here, capsys):
    yaml_file = bm25_setup(here)
    chunks_file(here).unlink()
    assert "run chunk" in fails(capsys, "index", yaml_file)
    assert not index_file(here).exists()


# an index is not a search: nothing goes in the list of the questions
def test_index_logs_nothing(here):
    cli("index", bm25_setup(here))
    assert not (here / "data").exists()


# --- sizes: how big the saved files are ---

def test_sizes_prints(indexed, here, capsys):
    before = {p: p.read_bytes() for p in here.rglob("*") if p.is_file()}
    lines = [line for line in run(capsys, "sizes", indexed).out.splitlines() if line]
    chunks, index = chunks_file(here).stat().st_size, index_file(here).stat().st_size
    assert [re.split(r"\s{2,}", line) for line in lines] == [
        ["documents", "-"], ["chunks", human_readable_bytes(chunks)], ["index", human_readable_bytes(index)], ["vectors", "-"],
        ["ingest cache", "-"], ["vector cache", "-"], ["total", human_readable_bytes(chunks + index)]]
    assert len({len(line) for line in lines}) == 1      # the numbers end in the same column
    assert {p: p.read_bytes() for p in here.rglob("*") if p.is_file()} == before


def test_sizes_before_anything_was_made(here, capsys):
    (here / "exp.yaml").write_text("seed: 3\n")
    assert run(capsys, "sizes", here / "exp.yaml").out.splitlines()[-1].split() == ["total", "0.0", "B"]
    assert "not here" in fails(capsys, "sizes", here / "not here.yaml")
