# search with the reranker (R5γ, D149): on or off from the yaml, --rerank / --no-rerank win over the yaml,
# the score of the reranker is shown as R, the model and the texts load once
# fake models: the embedder of test_cli_embed, and a reranker with hand-picked scores
import io
import re

import numpy as np
import pytest

from rag_fs.cli import main
from rag_fs.index.greeklish import greek_question
from rag_fs.index.store import SearchIndex
from rag_fs.ingest.file_scanner import file_sha256
from test_cli_embed import CHUNKS, MODELS, chunks_file, fails, fake, here, setup  # noqa: F401

THESIS, CODE, NOTES, EMPTY = (c.chunk_id for c in CHUNKS)
TEXTS = {c.chunk_id: c.index_text for c in CHUNKS}
ID_OF = {text: chunk_id for chunk_id, text in TEXTS.items()}
MODELS2 = MODELS + "  reranker: fake/reranker\n"
SCORES = {THESIS: 1.25, CODE: -4.0, NOTES: -6.5, EMPTY: 7.5}
BEST_FIRST = [EMPTY, THESIS, CODE, NOTES]
LINE = re.compile(r"(?:> )*(\d+)\. (-?\d+\.\d+) (.+?)(?:  \[(.*)\])?")


class FakeCrossEncoder:
    made: list = []
    calls: list = []
    missing: set = set()

    def __init__(self, name, device=None, local_files_only=False):
        if name in FakeCrossEncoder.missing:
            raise OSError("not in the cache")
        FakeCrossEncoder.made.append((name, device, local_files_only))
        self.max_seq_length = 8192
        self.device = "cpu"

    def half(self):
        return self

    def predict(self, pairs, batch_size=32, show_progress_bar=None, **_):
        FakeCrossEncoder.calls.append(list(pairs))
        return np.array([SCORES[ID_OF[text]] for _, text in pairs], dtype=np.float32)


@pytest.fixture
def cross(fake, monkeypatch):
    import sys
    FakeCrossEncoder.made = []
    FakeCrossEncoder.calls = []
    FakeCrossEncoder.missing = set()
    monkeypatch.setattr(sys.modules["sentence_transformers"], "CrossEncoder", FakeCrossEncoder, raising=False)
    return FakeCrossEncoder


def make(here, capsys, **changes):
    changes.setdefault("models", MODELS2)
    changes.setdefault("retrieval", "")          # no setting in the yaml: the defaults of config.py
    yaml_file = setup(here, **changes)
    main(["index", str(yaml_file)])
    main(["embed", str(yaml_file)])
    capsys.readouterr()
    return yaml_file


@pytest.fixture
def ready(here, fake, cross, capsys):
    yaml_file = make(here, capsys)
    fake.made = []
    fake.encoded = []
    return yaml_file


def search(capsys, yaml_file, *more):
    main(["search", str(yaml_file), *more])
    return capsys.readouterr().out


def results(out):
    """(place, score, chunk id, what the brackets say or None)"""
    return [(int(m[1]), float(m[2]), m[3], m[4]) for m in map(LINE.fullmatch, out.splitlines()) if m]


def ids(out):
    return [r[2] for r in results(out)]


# --- on or off ---

def test_on_by_default(ready, cross, capsys):
    assert ids(search(capsys, ready, "retriever")) == BEST_FIRST
    assert cross.made == [("fake/reranker", "cpu", True)]


def test_off_in_the_yaml(here, fake, cross, capsys):
    yaml_file = make(here, capsys, retrieval="  rerank: false\n")
    out = search(capsys, yaml_file, "retriever")
    assert ids(out) != BEST_FIRST and " R" not in out
    assert cross.made == [] and cross.calls == []


def test_flag_turns_it_on(here, fake, cross, capsys):
    yaml_file = make(here, capsys, retrieval="  rerank: false\n")
    assert ids(search(capsys, yaml_file, "retriever", "--rerank")) == BEST_FIRST
    assert len(cross.made) == 1


def test_flag_turns_it_off(ready, cross, capsys):
    out = search(capsys, ready, "retriever", "--no-rerank")
    assert ids(out) != BEST_FIRST
    assert cross.made == []
    assert not re.search(r"\brerank\b", out)


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_every_mode_can_rerank(ready, cross, capsys, mode):
    assert ids(search(capsys, ready, "retriever", "--mode", mode)) == BEST_FIRST


def test_bm25_can_rerank_without_the_embedder(ready, fake, cross, capsys):
    out = search(capsys, ready, "retriever", "--mode", "bm25")
    found = ids(search(capsys, ready, "retriever", "--mode", "bm25", "--no-rerank"))
    assert len(found) == 2 and set(ids(out)) == set(found)
    assert ids(out) == [i for i in BEST_FIRST if i in found]
    assert len(cross.made) == 1 and fake.made == []


def test_bm25_rerank_does_not_need_embed(here, fake, cross, capsys):
    yaml_file = setup(here, models=MODELS2, retrieval="")
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert ids(search(capsys, yaml_file, "retriever", "--mode", "bm25")) != []


# --- what the reranker reads ---

def test_reads_the_texts_of_the_chunks(ready, cross, capsys):
    search(capsys, ready, "retriever", "-n", "1")
    (pairs,) = cross.calls
    assert {q for q, _ in pairs} == {"retriever"}
    assert sorted(t for _, t in pairs) == sorted(TEXTS.values())


def test_gets_the_greek_question_and_the_log_what_was_typed(ready, here, cross, capsys):
    search(capsys, ready, "ptyxiakh")
    lookup = SearchIndex.load(here / "out" / "index" / "index-content_aware.pkl", file_sha256(chunks_file(here))).lookup
    greek = greek_question("ptyxiakh", lookup)
    assert greek != "ptyxiakh"
    assert {q for q, _ in cross.calls[0]} == {greek}
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "ptyxiakh\n"


def test_n_cuts_after_the_reranker(ready, capsys):
    assert ids(search(capsys, ready, "retriever", "-n", "2")) == BEST_FIRST[:2]


def test_reranker_limit_of_the_yaml(here, fake, cross, capsys, monkeypatch):
    seen = []
    real = cross.predict
    monkeypatch.setattr(cross, "predict", lambda self, pairs, **kw: (seen.append(self.max_seq_length), real(self, pairs, **kw))[1])
    yaml_file = make(here, capsys, models=MODELS2 + "  reranker_max_tokens: 256\n")
    search(capsys, yaml_file, "retriever")
    assert seen == [256]


def test_batch_size_of_the_yaml(here, fake, cross, capsys, monkeypatch):
    seen = []
    real = cross.predict
    monkeypatch.setattr(cross, "predict", lambda self, pairs, batch_size, **kw: (seen.append(batch_size), real(self, pairs, **kw))[1])
    yaml_file = make(here, capsys, models=MODELS2 + "  reranker_batch_size: 5\n")      # batch_size is 3
    search(capsys, yaml_file, "retriever")
    assert seen == [5]
    assert {call["batch_size"] for call in fake.encoded} == {3}


def test_bad_batch_size_loads_nothing(here, fake, cross, capsys):
    yaml_file = setup(here, models=MODELS2 + "  reranker_batch_size: 0\n", retrieval="")
    with pytest.raises(ValueError, match="reranker_batch_size"):
        main(["search", str(yaml_file), "retriever"])
    assert cross.made == [] and fake.made == []


# --- what it prints ---

def test_hybrid_brackets(ready, capsys):
    plain = {r[2]: r for r in results(search(capsys, ready, "the retriever finds chunks", "--no-rerank"))}
    shown = results(search(capsys, ready, "the retriever finds chunks"))
    assert [r[2] for r in shown] == BEST_FIRST
    for place, score, chunk_id, brackets in shown:
        assert score == plain[chunk_id][1]                                         # still the score of the hybrid
        assert brackets == f"{plain[chunk_id][3]} R{SCORES[chunk_id]:.2f}"         # B2 D1 R-4.00


@pytest.mark.parametrize("mode", ["bm25", "dense"])
def test_other_modes_show_only_the_reranker(ready, capsys, mode):
    plain = {r[2]: r for r in results(search(capsys, ready, "retriever", "--mode", mode, "--no-rerank"))}
    assert plain and all(r[3] is None for r in plain.values())
    for place, score, chunk_id, brackets in results(search(capsys, ready, "retriever", "--mode", mode)):
        assert score == plain[chunk_id][1]
        assert brackets == f"R{SCORES[chunk_id]:.2f}"


def test_a_zero_score_is_shown(ready, cross, capsys, monkeypatch):
    monkeypatch.setitem(SCORES, CODE, 0.0)
    shown = {r[2]: r[3] for r in results(search(capsys, ready, "retriever"))}
    assert shown[CODE].endswith(" R0.00")


def test_files_follow_the_reranker(ready, capsys):
    out = search(capsys, ready, "retriever")
    assert "files: empty.pdf, σχολή/πτυχιακή.docx, src/retriever.py, my notes.txt" in out.splitlines()


def test_time_of_the_reranker(ready, capsys):
    out = search(capsys, ready, "retriever")
    (line,) = [l for l in out.splitlines() if l.startswith("search ")]
    assert re.search(r"\brerank \d+\.\d\b", line)


def test_texts_are_not_printed_unasked(ready, capsys):
    # the reranker needs the texts in memory; only --text prints them
    out = search(capsys, ready, "retriever")
    assert "the retriever finds chunks" not in out and "File: " not in out


@pytest.mark.parametrize("flag", ["--rerank", "--no-rerank"])
def test_text_still_works(ready, capsys, flag):
    out = search(capsys, ready, "retriever", "--text", flag)
    assert all(text in out for text in TEXTS.values())


def test_nothing_found(ready, capsys):
    out = search(capsys, ready, "zzzzzz", "--mode", "bm25")
    assert "No results" in out


# --- it loads once ---

def test_ask_loads_once(ready, fake, cross, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("retriever\nptyxiakh\nnotes\n"))
    main(["search", str(ready)])
    out = capsys.readouterr().out
    assert ids(out) == BEST_FIRST * 3
    assert len(cross.made) == 1 and len(fake.made) == 1
    assert len(cross.calls) == 3


def test_load_time_has_the_reranker(ready, cross, capsys, monkeypatch):
    import time
    real = cross.__init__

    def slow(self, *args, **kw):
        time.sleep(0.2)
        real(self, *args, **kw)
    monkeypatch.setattr(cross, "__init__", slow)
    out = search(capsys, ready, "retriever")
    load = re.search(r"^load (\d+) ms$", out, re.M)
    assert load and int(load[1]) >= 200


# --- errors ---

def test_reranker_not_downloaded(ready, cross, capsys):
    cross.missing = {"fake/reranker"}
    err = fails(capsys, "search", ready, "retriever")
    assert "fake/reranker" in err
    assert "--no-rerank" in err                  # says how to search without it
    assert "Traceback" not in err


def test_embedder_not_downloaded_is_not_about_the_reranker(ready, fake, capsys):
    fake.missing = {"fake/model"}
    err = fails(capsys, "search", ready, "retriever")
    assert "fake/model" in err and "--no-rerank" not in err.split("error:")[-1]


def test_not_downloaded_does_not_matter_when_off(ready, cross, capsys):
    cross.missing = {"fake/reranker"}
    assert ids(search(capsys, ready, "retriever", "--no-rerank")) != []


def test_no_reranker_name_in_the_yaml(here, fake, cross, capsys):
    yaml_file = make(here, capsys, models=MODELS + "  reranker: \"\"\n")
    assert "reranker" in fails(capsys, "search", yaml_file, "retriever").split("error:")[-1]


@pytest.mark.parametrize("args", [[""], ["retriever", "-n", "0"]])
def test_wrong_input_loads_nothing(ready, fake, cross, capsys, args):
    fails(capsys, "search", ready, *args)
    assert cross.made == [] and fake.made == []


def test_no_index_loads_nothing(here, fake, cross, capsys):
    yaml_file = setup(here, models=MODELS2, retrieval="")
    assert "run index" in fails(capsys, "search", yaml_file, "retriever", "--mode", "bm25")
    assert cross.made == []


def test_no_vectors_loads_nothing(here, fake, cross, capsys):
    yaml_file = setup(here, models=MODELS2, retrieval="")
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert "run embed" in fails(capsys, "search", yaml_file, "retriever")
    assert cross.made == [] and fake.made == []
