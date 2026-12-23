# alfa eval: every question is searched in every way, one line of the csv for each
import csv
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from helpers.cli import MODELS, cli, fails, loaded_after, run, setup
from rag_fs.config import load_config
from rag_fs.eval.label import load_queries, save_queries
from rag_fs.ingest.file_scanner import file_sha256
from rag_fs.models import Chunk, Document, GoldSpan, Query, save_jsonl

TEXTS = {"home/lease.txt": "The rent of the flat is 450 euro every month.",
         "home/cat.txt": "The cat is called Moka and eats twice a day.",
         "σχολή/ασκηση.txt": "Η προθεσμία της άσκησης είναι στις 20 Μαΐου.",
         "old/bills.txt": "The electricity of the flat was 80 euro in March."}
MODELS2 = MODELS + "  reranker: fake/reranker\n"
WAYS = [("bm25", "0"), ("bm25", "1"), ("dense", "0"), ("dense", "1"), ("hybrid", "0"), ("hybrid", "1")]


def doc(path, text):
    return Document(Path(path), "root_0", ".txt", text, 0.0, "prose", "ok", f"sha of {path}")


def whole(path, text):
    return Chunk(f"{path}#0-{len(text)}", Path(path), 0, len(text), text, text, "prose", "content_aware")


def query(qid, text, path, answer, split, kind="prose", **more):
    start = TEXTS[path].index(answer)
    gold = [GoldSpan(Path(path), start, start + len(answer), answer, f"sha of {path}")]
    return Query(qid, "t" + qid[1:], kind, split, text, gold, "me", language="en", **more)


QUERIES = [query("q001", "how much is the rent of the flat", "home/lease.txt", "450 euro", "dev"),
           query("q002", "Moka", "home/cat.txt", "Moka", "dev", "lexical", key_term="Moka", key_term_loc="content"),
           query("q003", "προθεσμία άσκησης", "σχολή/ασκηση.txt", "20 Μαΐου", "test")]


class FakeCrossEncoder:
    made = 0

    def __init__(self, name, device=None, local_files_only=False):
        FakeCrossEncoder.made += 1
        self.max_seq_length = 8192
        self.device = "cpu"

    def half(self):
        return self

    # the longest text first, whatever the question
    def predict(self, pairs, batch_size=32, show_progress_bar=None, **_):
        return np.array([len(text) for _, text in pairs], dtype=np.float32)


@pytest.fixture
def cross(fake, monkeypatch):
    FakeCrossEncoder.made = 0
    monkeypatch.setattr(sys.modules["sentence_transformers"], "CrossEncoder", FakeCrossEncoder, raising=False)
    return FakeCrossEncoder


def make(here, capsys, queries=QUERIES, texts=TEXTS, models=MODELS2, retrieval="  pool_size: 30\n", embed=True):
    yaml_file = setup(here, [whole(*item) for item in texts.items()], models=models, retrieval=retrieval)
    text = yaml_file.read_text(encoding="utf-8")
    yaml_file.write_text(text.replace("ingest:\n", "ingest:\n  documents: documents.jsonl\n")
                         + "eval:\n  queries: questions.jsonl\n  results: out/results\n", encoding="utf-8")
    save_jsonl([doc(*item) for item in TEXTS.items()], here / "documents.jsonl")
    save_queries(queries, here / "questions.jsonl")
    cli("index", yaml_file)
    if embed:
        cli("embed", yaml_file)
    capsys.readouterr()
    return yaml_file


@pytest.fixture
def evals(here, fake, cross, capsys):
    yaml_file = make(here, capsys)
    fake.forget()
    return yaml_file


# only words, no model at all
@pytest.fixture
def words(here, capsys):
    return make(here, capsys, models="", embed=False)


BM25 = ("--mode", "bm25", "--no-rerank")


def rows(here, name=None):
    files = [here / "out" / "results" / f"{name}.csv"] if name else sorted((here / "out" / "results").glob("*.csv"))
    assert len(files) == 1
    with open(files[0], encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def nothing_saved(here):
    return not (here / "out" / "results").exists()


# ---------- the usual run ----------

def test_all_the_ways_on_dev(evals, here, capsys):
    run(capsys, "eval", evals)
    found = rows(here)
    assert [(r["qid"], r["mode"], r["rerank"]) for r in found] == [(q, *way) for q in ("q001", "q002") for way in WAYS]
    assert {r["split"] for r in found} == {"dev"}
    assert all(r["ms_rerank"] != "" if r["rerank"] == "1" else r["ms_rerank"] == "" for r in found)


def test_the_models_load_once(evals, fake, cross, capsys):
    run(capsys, "eval", evals)
    assert len(fake.made) == 1 and cross.made == 1


# worked out by hand: both flat files have words of q001, and the reranker puts the longest first
def test_numbers_by_hand(evals, here, capsys):
    run(capsys, "eval", evals, "--mode", "bm25")
    by = {(r["qid"], r["rerank"]): r for r in rows(here)}
    assert (by["q001", "0"]["hit_1"], by["q001", "0"]["rr"]) == ("1", "1.0")
    assert (by["q001", "1"]["hit_1"], by["q001", "1"]["hit_5"]) == ("0", "1")
    assert by["q001", "1"]["final_rank"] == "2" and by["q001", "1"]["pool_rank"] == "1"
    assert by["q002", "0"]["evidence_type"] == "lexical" and by["q002", "0"]["key_term_loc"] == "content"


@pytest.mark.parametrize("flags, ways", [
    (["--mode", "dense"], [("dense", "0"), ("dense", "1")]),
    (["--no-rerank"], [w for w in WAYS if w[1] == "0"]),
    (["--rerank"], [w for w in WAYS if w[1] == "1"]),
    (["--mode", "hybrid", "--rerank"], [("hybrid", "1")])])
def test_only_some_ways(evals, here, capsys, flags, ways):
    run(capsys, "eval", evals, *flags)
    assert [(r["mode"], r["rerank"]) for r in rows(here) if r["qid"] == "q001"] == ways


def test_bm25_needs_no_model(words, here, capsys):
    run(capsys, "eval", words, *BM25)
    assert [r["qid"] for r in rows(here)] == ["q001", "q002"]


def test_bm25_is_light(words):
    code = "from rag_fs.cli import main\nmain(['eval', sys.argv[1], '--mode', 'bm25', '--no-rerank'])"
    assert loaded_after(["sentence_transformers", "torch", "pandas", "rag_fs.ingest.pipeline"], code, words) == "[]"


# ---------- what is printed ----------

def table(out, title):
    lines = out.split(title, 1)[1].splitlines()[2:]
    found = {}
    for line in lines:
        if not line.strip():
            break
        name, *numbers = re.split(r"\s{2,}", line.strip())
        found[name] = numbers
    return found


def test_the_averages_are_printed(words, here, capsys):
    out = run(capsys, "eval", words, *BM25).out
    assert "dev: 2 questions" in out and "4 chunks" in out
    assert table(out, "all, 2 questions")["bm25"][:6] == ["1.000"] * 6
    assert set(table(out, "prose, 1 question")) == set(table(out, "lexical, 1 question")) == {"bm25"}
    assert "structured" not in out and str(Path("out/results")) in out


def test_a_line_for_every_way(evals, capsys):
    out = run(capsys, "eval", evals).out
    assert list(table(out, "all, 2 questions")) == ["bm25", "bm25 + rerank", "dense", "dense + rerank", "hybrid", "hybrid + rerank"]


# recall is about the pool, its size is a setting
def test_the_real_pool_size_is_printed(here, capsys):
    out = run(capsys, "eval", make(here, capsys, models="", embed=False, retrieval="  pool_size: 12\n"), *BM25).out
    assert "recall@12" in out and "recall@30" not in out


# questions are private and can be personal: only their number is written
def test_the_text_of_the_questions_is_nowhere(words, here, capsys):
    out = run(capsys, "eval", words, *BM25)
    files = "".join(p.read_text(encoding="utf-8") for p in (here / "out" / "results").iterdir())
    assert "how much is the rent" not in out.out + out.err + files


def test_eval_leaves_no_trace(words, here, capsys):
    before = {p: p.read_bytes() for p in here.rglob("*") if p.is_file()}
    run(capsys, "eval", words, *BM25)
    assert {p: p.read_bytes() for p in before} == before
    new = {p for p in here.rglob("*") if p.is_file()} - set(before)
    assert {p.parent for p in new} == {here / "out" / "results"}


# ---------- dev and test ----------

def test_test_only_when_asked(words, here, capsys):
    out = run(capsys, "eval", words, "--split", "test", *BM25).out
    assert [(r["qid"], r["split"]) for r in rows(here)] == [("q003", "test")]
    assert "once" in out


def test_dev_says_nothing_about_test(words, capsys):
    assert "once" not in run(capsys, "eval", words, *BM25).out


def test_split_has_two_values(words, here, capsys):
    fails(capsys, "eval", words, "--split", "all")
    assert nothing_saved(here)


# ---------- the saved files ----------

def test_names(words, here, capsys):
    run(capsys, "eval", words, *BM25)
    (name,) = [p.stem for p in (here / "out" / "results").glob("*.csv")]
    assert re.fullmatch(r"dev-content_aware-\d{4}-\d\d-\d\d-\d{6}", name)
    run(capsys, "eval", words, *BM25, "--name", "δοκιμή 1")
    assert len(rows(here, "δοκιμή 1")) == 2


def test_the_yaml_next_to_it(words, here, capsys):
    run(capsys, "eval", words, *BM25, "--name", "a")
    saved = here / "out" / "results" / "a.yaml"
    assert load_config(saved) == load_config(words)
    notes = "".join(line for line in saved.read_text(encoding="utf-8").splitlines(True) if line.startswith("#"))
    assert file_sha256(here / "questions.jsonl") in notes
    assert file_sha256(here / "out" / "chunks" / "chunks-content_aware.jsonl") in notes
    assert "split dev, 2 questions" in notes and "4 chunks" in notes


# found before the search, not after an hour
def test_the_same_name_twice(words, here, capsys, monkeypatch):
    run(capsys, "eval", words, *BM25, "--name", "a")
    before = (here / "out" / "results" / "a.csv").read_bytes()
    monkeypatch.setattr("rag_fs.eval.run.evaluate", lambda *_, **__: pytest.fail("it searched"))
    assert "a.csv" in fails(capsys, "eval", words, *BM25, "--name", "a")
    assert (here / "out" / "results" / "a.csv").read_bytes() == before


@pytest.mark.parametrize("name", ["", " ", ".", "..", "../a", "sub/a", "/tmp/a"])
def test_a_name_is_not_a_path(words, here, capsys, name):
    assert "--name" in fails(capsys, "eval", words, *BM25, "--name", name)
    assert nothing_saved(here)


def test_a_dot_in_the_name(words, here, capsys):
    run(capsys, "eval", words, *BM25, "--name", "rrf0.5")
    assert {p.name for p in (here / "out" / "results").iterdir()} == {"rrf0.5.csv", "rrf0.5.yaml"}


# ---------- it stops before it searches ----------

def stopped(here, capsys, yaml_file, *flags):
    err = fails(capsys, "eval", yaml_file, *(flags or BM25))
    assert nothing_saved(here)
    return err


def change(here, **changes):
    queries = load_queries(here / "questions.jsonl")
    queries[0] = replace(queries[0], **changes)
    save_queries(queries, here / "questions.jsonl")


def test_no_questions(words, here, capsys):
    (here / "questions.jsonl").unlink()
    assert "questions.jsonl" in stopped(here, capsys, words)


# a new question must not be left out in silence
def test_a_question_without_split(words, here, capsys):
    change(here, split="")
    err = stopped(here, capsys, words)
    assert "q001" in err and "--split" in err


def test_nothing_in_this_split(here, capsys):
    yaml_file = make(here, capsys, queries=QUERIES[:2], models="", embed=False)
    assert "test" in stopped(here, capsys, yaml_file, "--split", "test", *BM25)


def test_no_documents(words, here, capsys):
    (here / "documents.jsonl").unlink()
    assert "ingest" in stopped(here, capsys, words)


def test_an_answer_that_moved(words, here, capsys):
    change(here, gold=[replace(QUERIES[0].gold[0], char_start=0, char_end=8)])
    err = stopped(here, capsys, words)
    assert "q001" in err and "home/lease.txt" in err


def test_a_question_with_no_right_chunk(here, capsys):
    texts = {path: text for path, text in TEXTS.items() if path != "home/cat.txt"}
    err = stopped(here, capsys, make(here, capsys, texts=texts, models="", embed=False))
    assert "q002" in err and "q001" not in err


def test_chunks_of_older_documents(here, capsys):
    texts = TEXTS | {"home/lease.txt": "The rent of the flat is 400 euro every month."}
    err = stopped(here, capsys, make(here, capsys, texts=texts, models="", embed=False))
    assert "home/lease.txt" in err and "chunk" in err


@pytest.mark.parametrize("top_k", ["3", "0", "five", "5.5", "true"])
def test_top_k_less_than_the_metrics_look_at(here, capsys, top_k):
    err = stopped(here, capsys, make(here, capsys, models="", embed=False, retrieval=f"  top_k: {top_k}\n"))
    assert "top_k" in err and "5" in err


def test_top_k_of_10_is_fine(here, capsys):
    run(capsys, "eval", make(here, capsys, models="", embed=False, retrieval="  top_k: 10\n"), *BM25)
    assert len(rows(here)) == 2


def test_no_vectors(here, fake, cross, capsys):
    assert "embed" in stopped(here, capsys, make(here, capsys, embed=False), "--no-rerank")
