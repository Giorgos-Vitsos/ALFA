# search with the modes that use vectors, dense and hybrid (D143, D147): the question becomes Greek if it was greeklish (D139),
# the mode comes from the yaml unless --mode says otherwise, and every mode shows the files and the time of each stage
import io
import re
import time
from dataclasses import replace

import pytest

from helpers.chunks import file_chunk
from helpers.cli import (
    CHUNKS, LINE, MODELS, answers, ask, fails, load_index, load_vectors, results, run, search, setup,
    with_retrieval,
)
from helpers.models import vector_of
from rag_fs.config import load_config
from rag_fs.index.embedder import Embedder
from rag_fs.index.greeklish import general_words, greek_question
from rag_fs.index.vectors import VectorIndex
from rag_fs.retrieve.retriever import Retriever, rank_files

THESIS, CODE, NOTES, EMPTY = (c.chunk_id for c in CHUNKS)
PATH_OF = {c.chunk_id: c.file_path for c in CHUNKS}
both = pytest.mark.parametrize("mode", ["dense", "hybrid"])


# what the vectors answer for the text the model was given
def nearest(here, text, n=10):
    found = load_vectors(here).search(vector_of(text), n)
    return [(place, round(score, 3), chunk_id, None) for place, (chunk_id, score) in enumerate(found, start=1)]


# what the Retriever gives for the same yaml, built by hand
def direct(here, yaml_file, question, n=10, mode="hybrid"):
    config = load_config(yaml_file)
    retrieval = replace(config.retrieval, pool_size=max(config.retrieval.pool_size, n), top_k=n)
    return Retriever(retrieval, load_index(here), load_vectors(here), Embedder(config.models)).search(question, mode)


def same(out, result):
    assert [(r[0], r[2]) for r in results(out)] == [(place, h.chunk_id) for place, h in enumerate(result.final, start=1)]
    assert [r[1] for r in results(out)] == [pytest.approx(h.score, abs=0.0001) for h in result.final]


# the places in the two lists, "B1 D-" -> (1, 0)
def places(row):
    found = re.fullmatch(r"B(\d+|-) D(\d+|-)", row[3] or "")
    assert found, row
    return tuple(0 if place == "-" else int(place) for place in found.groups())


def has_brackets(out):
    return any(r[3] is not None for r in results(out))


def files_lines(out):
    return [line[len("files: "):].split(", ") for line in out.splitlines() if line.startswith("files: ")]


def search_lines(out):
    return [line for line in out.splitlines() if re.match(r"(?:> )*search ", line)]


def asked(fake):
    return [call["texts"] for call in fake.encoded]


# --- which mode ---

def test_default_is_hybrid_from_the_yaml(ready, fake, capsys):
    out = search(capsys, ready, "retriever")
    assert has_brackets(out)
    assert results(out) == results(search(capsys, ready, "retriever", "--mode", "hybrid"))
    assert len(fake.made) == 2


def test_yaml_can_make_bm25_the_default(ready, fake, capsys):
    out = search(capsys, with_retrieval(ready, "retriever: bm25"), "retriever")
    assert results(out) != [] and not has_brackets(out)
    assert fake.made == [] and fake.encoded == []


def test_yaml_can_make_dense_the_default(ready, fake, capsys):
    out = search(capsys, with_retrieval(ready, "retriever: dense"), "retriever")
    assert results(out) != [] and not has_brackets(out)
    assert results(out) == results(search(capsys, ready, "retriever", "--mode", "dense"))
    assert len(fake.made) == 2


def test_mode_flag_wins_over_the_yaml(ready, fake, capsys):
    with_retrieval(ready, "retriever: bm25")
    assert has_brackets(search(capsys, ready, "retriever", "--mode", "hybrid"))
    assert len(fake.made) == 1


def test_bm25_never_loads_the_model(ready, fake, capsys):
    assert results(search(capsys, ready, "retriever", "--mode", "bm25")) != []
    assert fake.made == [] and fake.encoded == []


@pytest.mark.parametrize("bad", ["semantic", "BM25", "\"\""])
def test_unknown_mode_in_the_yaml(ready, fake, capsys, bad):
    assert "mode" in fails(capsys, "search", with_retrieval(ready, f"retriever: {bad}"), "retriever").lower()
    assert fake.made == []


@pytest.mark.parametrize("mode", ["", "Dense", "vector", "Hybrid", "rrf"])
def test_unknown_mode_flag(ready, fake, capsys, mode):
    fails(capsys, "search", ready, "retriever", "--mode", mode)
    assert fake.made == []


# --- the model ---

# the model of the yaml, with the prompt for questions, one question at a time
def test_search_asks_the_model(ready, fake, capsys):
    search(capsys, ready, "the retriever", "--mode", "dense")
    assert fake.made == [("fake/model", "cpu", True)]
    assert asked(fake) == [["the retriever"]]
    assert fake.encoded[0]["prompt"] == "q: "


# greeklish becomes Greek before the model sees it (D139); Greek and English stay as they are
@pytest.mark.parametrize("question", ["ptyxiakh", "h ptyxiakh mou", "ptyxiakh douleyei", "retriever", "η πτυχιακή μου",
                                      "the ptyxiakh retriever"])
def test_dense_greeklish(ready, here, fake, capsys, question):
    out = search(capsys, ready, question, "--mode", "dense")
    text = greek_question(question, load_index(here).lookup, general_words())
    assert asked(fake) == [[text]]
    assert results(out) == nearest(here, text)


@both
def test_model_gets_the_greek_question(ready, here, fake, capsys, mode):
    search(capsys, ready, "ptyxiakh", "--mode", mode)
    assert asked(fake) == [[greek_question("ptyxiakh", load_index(here).lookup, general_words())]]
    assert "πτυχιακ" in asked(fake)[0][0]


# --- what dense answers ---

@pytest.mark.parametrize("question", ["the retriever finds chunks", "notes", "Η πτυχιακή μου δουλεύει", "empty.pdf"])
def test_dense_answers(ready, here, capsys, question):
    assert results(search(capsys, ready, question, "--mode", "dense")) == nearest(here, question)


def test_dense_finds_the_chunk(ready, capsys):
    assert results(search(capsys, ready, "retriever finds chunks src py", "--mode", "dense"))[0][2] == CODE


# the nearest chunks always exist: a question without known words still gets answers
@pytest.mark.parametrize("question", ["zzzzzz", "!!", "kiwi banana"])
def test_dense_always_answers(ready, capsys, question):
    out = search(capsys, ready, question, "--mode", "dense")
    assert len(results(out)) == 4
    assert "No results" not in out


# --- what hybrid answers ---

@pytest.mark.parametrize("question", ["retriever", "ptyxiakh", "notes about", "empty.pdf", "zzzzzz"])
def test_hybrid_prints_what_the_retriever_gives(ready, here, capsys, question):
    same(search(capsys, ready, question, "--mode", "hybrid"), direct(here, ready, question))


def test_hybrid_brackets_are_the_places(ready, here, capsys):
    out = search(capsys, ready, "the retriever finds chunks", "--mode", "hybrid")
    result = direct(here, ready, "the retriever finds chunks")
    assert [places(r) for r in results(out)] == [(h.bm25_rank or 0, h.dense_rank or 0) for h in result.final]


# the empty pdf has no words for the question, but dense always answers
def test_hybrid_shows_a_dash_for_one_side(ready, capsys):
    out = search(capsys, ready, "the retriever finds chunks", "--mode", "hybrid")
    bm25, dense = {r[2]: places(r) for r in results(out)}[EMPTY]
    assert bm25 == 0 and dense > 0
    assert re.search(r"empty\.pdf#0-0\s+\[B- D\d+\]", out)


def test_pool_size_of_the_yaml_is_used(ready, here, capsys):
    with_retrieval(ready, "pool_size: 2")
    out = search(capsys, ready, "the retriever finds chunks", "--mode", "hybrid", "-n", "1")
    same(out, direct(here, ready, "the retriever finds chunks", n=1))


def test_n_larger_than_pool_size(ready, capsys):
    out = search(capsys, with_retrieval(ready, "pool_size: 2"), "retriever", "--mode", "hybrid", "-n", "3")
    assert len(results(out)) == 3


def test_rrf_k_of_the_yaml_is_used(ready, capsys):
    out = search(capsys, with_retrieval(ready, "rrf_k: 0"), "retriever", "--mode", "hybrid")
    assert results(out)[0][1] >= 0.5          # 1/(0 + 1) and more, not 1/61


# --- what is printed ---

def test_hybrid_score_has_four_digits(ready, capsys):
    assert re.search(r"^1\. 0\.\d{4} ", search(capsys, ready, "retriever", "--mode", "hybrid"), re.M)


@pytest.mark.parametrize("mode", ["bm25", "dense"])
def test_other_modes_have_three_digits_and_no_brackets(ready, capsys, mode):
    out = search(capsys, ready, "retriever", "--mode", mode)
    assert results(out) and not has_brackets(out)
    assert re.search(r"^1\. -?\d+\.\d{3} \S", out, re.M)


@both
@pytest.mark.parametrize("n,count", [("1", 1), ("2", 2), ("4", 4), ("10", 4), ("40", 4)])
def test_n(ready, capsys, mode, n, count):
    assert [r[0] for r in results(search(capsys, ready, "retriever", "--mode", mode, "-n", n))] == list(range(1, count + 1))


@both
def test_text(ready, capsys, mode):
    out = search(capsys, ready, "retriever finds chunks src py", "--mode", mode, "-n", "1", "--text")
    assert CHUNKS[1].index_text in out


# the log keeps what was typed, not the Greek made from it
@both
def test_log_keeps_what_was_typed(ready, here, capsys, mode):
    search(capsys, ready, "ptyxiakh", "--mode", mode)
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8").splitlines()[-1] == "ptyxiakh"


# --- the files line ---

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_files_line(ready, capsys, mode):
    out = search(capsys, ready, "retriever", "--mode", mode)
    paths = [PATH_OF[r[2]].as_posix() for r in results(out)]
    assert files_lines(out) == [list(dict.fromkeys(paths))]


def test_files_line_comes_after_the_results(ready, capsys):
    lines = search(capsys, ready, "retriever", "--mode", "hybrid").splitlines()
    last_result = max(i for i, line in enumerate(lines) if LINE.fullmatch(line))
    first_files = min(i for i, line in enumerate(lines) if line.startswith("files: "))
    assert first_files > last_result


def test_files_line_is_rank_files(ready, here, capsys):
    out = search(capsys, ready, "notes about the retriever", "--mode", "hybrid", "-n", "3")
    result = direct(here, ready, "notes about the retriever", n=3)
    assert files_lines(out) == [[p.as_posix() for p in rank_files(result.final)]]


def test_no_files_line_without_results(ready, capsys):
    out = search(capsys, ready, "zzzzzz", "--mode", "bm25")
    assert "No results" in out
    assert files_lines(out) == []


# --- the times ---

STAGES = {"bm25": ["bm25"], "dense": ["embed_query", "dense"], "hybrid": ["bm25", "embed_query", "dense", "fusion"]}


@pytest.mark.parametrize("mode", STAGES)
def test_times_of_the_stages_that_ran(ready, capsys, mode):
    (line,) = search_lines(search(capsys, ready, "retriever", "--mode", mode))
    assert re.match(r"search \d+\.\d ms", line)
    for stage in STAGES["hybrid"]:
        assert bool(re.search(rf"\b{stage} \d+\.\d\b", line)) == (stage in STAGES[mode]), line
        assert bool(re.search(rf"\b{stage}\b", line)) == (stage in STAGES[mode]), line


@both
def test_one_load_and_one_search_time(ready, capsys, mode):
    out = search(capsys, ready, "retriever", "--mode", mode)
    assert len(re.findall(r"\d ?ms\b", out)) == 2
    assert re.search(r"load \d+ ms", out) and re.search(r"search \d+\.\d ms", out)


def test_search_time_is_the_total(ready, capsys, monkeypatch):
    real = Embedder.embed_query

    def slow(self, text):
        time.sleep(0.03)
        return real(self, text)
    monkeypatch.setattr(Embedder, "embed_query", slow)
    (line,) = search_lines(search(capsys, ready, "retriever", "--mode", "hybrid"))
    total = float(re.match(r"search (\d+\.\d) ms", line)[1])
    stages = [float(x) for x in re.findall(r"\b\w+ (\d+\.\d)\b", line.split("(", 1)[1])]
    assert total >= 30 and total >= sum(stages) - 0.5


# --- errors: a message that says what to run, not a traceback, and said before the slow model when possible ---

# also when hybrid comes from the yaml
@pytest.mark.parametrize("more", [["--mode", "dense"], ["--mode", "hybrid"], []])
def test_without_embed(here, fake, capsys, more):
    yaml_file = setup(here)
    run(capsys, "index", yaml_file)
    assert "run embed" in fails(capsys, "search", yaml_file, "retriever", *more)
    assert fake.made == []


def test_dense_without_index(here, fake, capsys):
    yaml_file = setup(here)
    run(capsys, "embed", yaml_file)
    fake.forget()
    assert "run index" in fails(capsys, "search", yaml_file, "retriever", "--mode", "dense")
    assert fake.made == []


@pytest.mark.parametrize("in_yaml", [True, False])
def test_bm25_does_not_need_embed(here, fake, capsys, in_yaml):
    yaml_file = setup(here)
    more = ["--mode", "bm25"]
    if in_yaml:
        more = []
        with_retrieval(yaml_file, "retriever: bm25")
    run(capsys, "index", yaml_file)
    assert results(search(capsys, yaml_file, "retriever", *more)) != []
    assert fake.made == []


# the chunks changed: index again was run, embed was not
def test_old_vectors(ready, here, capsys):
    setup(here, chunks=CHUNKS + [file_chunk("new.txt#0", "kiwi", "new.txt")])
    run(capsys, "index", ready)
    err = fails(capsys, "search", ready, "retriever", "--mode", "dense")
    assert "run embed" in err
    assert "Traceback" not in err


# another model in the yaml than the one that made the vectors
def test_other_model(ready, here, capsys):
    other = setup(here, models=MODELS.replace("fake/model", "other/model"), name="other.yaml")
    assert "run embed" in fails(capsys, "search", other, "retriever", "--mode", "dense")


@both
def test_model_not_downloaded(ready, fake, capsys, mode):
    fake.missing = {"fake/model"}
    err = fails(capsys, "search", ready, "retriever", "--mode", mode)
    assert "fake/model" in err
    assert "Traceback" not in err


@both
@pytest.mark.parametrize("wrong", [[""], ["retriever", "-n", "0"]])
def test_wrong_input(ready, fake, capsys, mode, wrong):
    fails(capsys, "search", ready, *wrong, "--mode", mode)
    assert fake.made == []


# --- the loop: everything loads once, before the first question ---

def test_ask_dense(ready, here, fake, capsys, monkeypatch):
    questions = ["retriever", "ptyxiakh", "notes about", "retriever"]
    out = ask(capsys, monkeypatch, ready, "".join(q + "\n" for q in questions), "--mode", "dense")
    lookup = load_index(here).lookup
    assert answers(out) == [nearest(here, greek_question(q, lookup)) for q in questions]
    assert len(fake.made) == 1 and len(fake.encoded) == 4


def test_ask_hybrid(ready, here, fake, capsys, monkeypatch):
    questions = ["retriever", "ptyxiakh", "notes about"]
    out = ask(capsys, monkeypatch, ready, "".join(q + "\n" for q in questions), "--mode", "hybrid", "-n", "3")
    assert len(fake.made) == 1 and len(fake.encoded) == 3
    assert len(files_lines(out)) == 3 and len(search_lines(out)) == 3
    assert [[r[2] for r in rows] for rows in answers(out)] == [[h.chunk_id for h in direct(here, ready, q, n=3).final] for q in questions]


def test_ask_loads_the_vectors_once(ready, capsys, monkeypatch):
    calls = []
    real = VectorIndex.load.__func__

    def counted(cls, *args):
        calls.append(args)
        return real(cls, *args)
    monkeypatch.setattr(VectorIndex, "load", classmethod(counted))
    ask(capsys, monkeypatch, ready, "retriever\nnotes\n", "--mode", "dense")
    assert len(calls) == 1


def test_ask_loads_the_model_before_the_first_question(ready, fake, capsys, monkeypatch):
    seen = []

    class Keyboard(io.StringIO):
        def readline(self, *args):
            seen.append(len(fake.made))
            return super().readline(*args)
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    search(capsys, ready, "--mode", "dense")
    assert seen and set(seen) == {1}
