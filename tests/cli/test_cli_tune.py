"""alfa tune: other settings on the dev questions, without changing any file of the user."""
import csv
import re

import pytest

from helpers.cli import MODELS, cli, fails, loaded_after, run, setup
from helpers.models import encoded_texts
from rag_fs.config import load_config
from rag_fs.eval.label import save_queries
from rag_fs.models import save_jsonl
from cli.test_cli_eval import MODELS2, QUERIES, TEXTS, WAYS, cross, doc  # noqa: F401 (cross is a fixture)

BM25 = ("--mode", "bm25", "--no-rerank")


# only the parsed text and the questions: no chunk, index or embed command before it
def make(here, queries=QUERIES, models=MODELS2, retrieval="  pool_size: 30\n"):
    yaml_file = setup(here, [], models=models, retrieval=retrieval)
    (here / "out" / "chunks" / "chunks-content_aware.jsonl").unlink()
    text = yaml_file.read_text(encoding="utf-8")
    yaml_file.write_text(text.replace("ingest:\n", "ingest:\n  documents: documents.jsonl\n").replace("index:\n", "index:\n  vector_cache: out/vectors.db\n")
                         + "eval:\n  queries: questions.jsonl\n  results: out/results\n", encoding="utf-8")
    save_jsonl([doc(*item) for item in TEXTS.items()], here / "documents.jsonl")
    save_queries(queries, here / "questions.jsonl")
    return yaml_file


@pytest.fixture
def words(here):
    return make(here, models="")


@pytest.fixture
def full(here, fake, cross):  # noqa: F811
    return make(here)


def rows(here):
    file, = (here / "out" / "results").glob("tune-*.csv")
    with open(file, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def nothing_saved(here):
    return not (here / "out" / "results").exists()


# ---------- the usual run ----------

def test_all_the_ways_for_every_setting(full, here, capsys):
    run(capsys, "tune", full, "--rrf-k", 10, "--pool-size", 20, 50)
    found = rows(here)
    assert [(r["setting"], r["qid"], r["mode"], r["rerank"]) for r in found] == [
        (s, q, *way) for s in ("yaml", "pool_size=20", "pool_size=50", "rrf_k=10") for q in ("q001", "q002") for way in WAYS]


# the final numbers must come from questions that no setting was chosen with
def test_never_the_test_questions(words, here, capsys):
    out, _ = run(capsys, "tune", words, *BM25, "--pool-size", 20)
    assert {r["split"] for r in rows(here)} == {"dev"}
    assert "2 questions" in out
    assert "--split" in fails(capsys, "tune", words, *BM25, "--pool-size", 20, "--split", "test")


@pytest.mark.parametrize("flag, value, setting", [("--pool-size", 20, "pool_size=20"), ("--rrf-k", 5, "rrf_k=5"), ("--overlap", 0.5, "overlap=0.5"),
                                                  ("--narrative-words", 50, "narrative_words=50"), ("--tabular-rows", 3, "tabular_rows=3")])
def test_every_flag(words, here, capsys, flag, value, setting):
    out, _ = run(capsys, "tune", words, *BM25, flag, value)
    assert {r["setting"] for r in rows(here)} == {"yaml", setting}
    assert re.search(rf"^{re.escape(setting)} ", out, re.M)


def test_the_models_load_once(full, fake, cross, capsys):  # noqa: F811
    run(capsys, "tune", full, "--narrative-words", 3, "--pool-size", 20)
    assert len(fake.made) == 1 and cross.made == 1


# the second time only the questions go to the model, the chunks are in the cache
def test_the_vectors_are_kept_for_the_next_time(full, here, fake, capsys):
    run(capsys, "tune", full, "--narrative-words", 3)
    assert any(text.startswith("File:") for text in encoded_texts(fake))
    fake.forget()
    for file in (here / "out" / "results").iterdir():  # the name has the second in it, and here both runs fit in one
        file.unlink()
    run(capsys, "tune", full, "--narrative-words", 3, "--pool-size", 20)
    assert not any(text.startswith("File:") for text in encoded_texts(fake))


def test_no_file_of_the_user_changes(full, here, capsys):
    before = {p: p.read_bytes() for p in here.rglob("*") if p.is_file()}
    run(capsys, "tune", full, "--narrative-words", 3)
    after = {p.relative_to(here).as_posix() for p in here.rglob("*") if p.is_file()} - {p.relative_to(here).as_posix() for p in before}
    assert all(p.read_bytes() == data for p, data in before.items())
    assert all(re.fullmatch(r"out/vectors\.db|out/results/tune-.*\.(csv|yaml)", name) for name in after)


def test_what_is_saved(words, here, capsys):
    out, err = run(capsys, "tune", words, *BM25, "--pool-size", 20)
    yaml_file, = (here / "out" / "results").glob("tune-*.yaml")
    text = yaml_file.read_text(encoding="utf-8")
    assert "tried yaml, pool_size=20" in text and "sha256 of the questions" in text
    assert load_config(yaml_file).retrieval.pool_size == 30
    assert f"saved in out/results/{yaml_file.stem}.csv" in out
    assert "tried 2/2 settings" in err


# compare reads the file of eval; this one has many settings in it and would mix them
def test_compare_does_not_read_it(words, here, capsys):
    run(capsys, "tune", words, *BM25, "--pool-size", 20)
    file, = (here / "out" / "results").glob("tune-*.csv")
    assert "not a csv with results of alfa eval" in fails(capsys, "compare", file)


# ---------- what stops it ----------

def test_nothing_to_try(words, here, capsys):
    assert "--pool-size 20 50" in fails(capsys, "tune", words, *BM25)
    assert "not in the yaml" in fails(capsys, "tune", words, *BM25, "--pool-size", 30)
    assert nothing_saved(here)


@pytest.mark.parametrize("flags, name", [(("--pool-size", 4), "pool_size"), (("--overlap", 1), "overlap"), (("--narrative-words", 0), "narrative_words")])
def test_wrong_values(words, here, capsys, flags, name):
    assert name in fails(capsys, "tune", words, *BM25, *flags)
    assert nothing_saved(here)


# the overlap of the yaml would eat every chunk of 3 words, and only the chunker can tell
def test_words_and_overlap_that_do_not_go_together(words, here, capsys):
    text = words.read_text(encoding="utf-8")
    words.write_text(text.replace("chunking:\n", "chunking:\n  overlap: 0.9\n"), encoding="utf-8")
    assert "overlap" in fails(capsys, "tune", words, *BM25, "--narrative-words", 3)
    assert nothing_saved(here)


def test_the_checks_of_the_questions(words, here, capsys):
    save_queries([q for q in QUERIES if q.split == "test"], here / "questions.jsonl")
    assert "no dev questions" in fails(capsys, "tune", words, *BM25, "--pool-size", 20)
    save_queries([], here / "questions.jsonl")
    assert "no questions" in fails(capsys, "tune", words, *BM25, "--pool-size", 20)


def test_no_parsed_text(words, here, capsys):
    (here / "documents.jsonl").unlink()
    assert "run ingest" in fails(capsys, "tune", words, *BM25, "--pool-size", 20)


def test_a_model_that_is_missing(full, fake, capsys):
    fake.missing = {"fake/model"}
    assert "fake/model" in fails(capsys, "tune", full, "--pool-size", 20)


# BM25 needs no model library at all
def test_bm25_loads_no_model(words):
    code = "from rag_fs.cli import main\nmain(['tune', sys.argv[1], '--mode', 'bm25', '--no-rerank', '--pool-size', '20'])"
    assert loaded_after(["torch", "sentence_transformers"], code, words) == "[]"
