"""alfa tune without the yaml: which settings are tried, what is built again, and the numbers of the table."""
import re
from dataclasses import replace
from pathlib import Path

import pytest

from rag_fs.config import ChunkingConfig, Config, RetrievalConfig
from rag_fs.eval import tune as module
from rag_fs.eval.compare import MIN_TOPICS, SEED
from rag_fs.eval.rows import K
from rag_fs.eval.stats import bootstrap
from rag_fs.eval.tune import SETTINGS, change, print_tuning, tune, variants
from rag_fs.models import Document, GoldSpan, Query

BASE = Config(retrieval=RetrievalConfig(pool_size=30, rrf_k=60), chunking=ChunkingConfig(narrative_words=400, overlap=0.2, tabular_rows=20))


# ---------- variants ----------

def test_the_yaml_is_first():
    assert variants(BASE, {}) == [("yaml", BASE)]


def test_only_one_setting_changes_at_a_time():
    found = variants(BASE, {"pool_size": [20, 50], "overlap": [0.1]})
    assert [name for name, _ in found] == ["yaml", "pool_size=20", "pool_size=50", "overlap=0.1"]
    assert [c.retrieval.pool_size for _, c in found] == [30, 20, 50, 30]
    assert [c.chunking.overlap for _, c in found] == [0.2, 0.2, 0.2, 0.1]


@pytest.mark.parametrize("name", list(SETTINGS))
def test_every_setting_goes_to_its_own_place(name):
    value = 0.5 if name == "overlap" else 77
    _, (label, config) = variants(BASE, {name: [value]})
    section = SETTINGS[name]
    assert label == f"{name}={value}"
    assert config == replace(BASE, **{section: replace(getattr(BASE, section), **{name: value})})


# the same run twice would only take time
def test_the_value_of_the_yaml_and_copies_are_left_out():
    assert [name for name, _ in variants(BASE, {"rrf_k": [60, 10, 10]})] == ["yaml", "rrf_k=10"]


# argparse gives None for a flag that was not written
def test_a_setting_without_values():
    assert len(variants(BASE, {"pool_size": None, "rrf_k": None})) == 1


# the slow ones need new chunks, so they come after all the fast ones
def test_the_slow_settings_are_last():
    names = [name for name, _ in variants(BASE, {"narrative_words": [100], "rrf_k": [10], "pool_size": [20]})]
    assert names == ["yaml", "pool_size=20", "rrf_k=10", "narrative_words=100"]


@pytest.mark.parametrize("name, value", [("pool_size", K - 1), ("pool_size", -1), ("rrf_k", 0), ("narrative_words", 0),
                                         ("tabular_rows", 0), ("overlap", 1.0), ("overlap", -0.1), ("overlap", float("nan"))])
def test_values_that_cannot_work(name, value):
    with pytest.raises(ValueError, match=name):
        variants(BASE, {name: [value]})


@pytest.mark.parametrize("name, value", [("pool_size", K), ("rrf_k", 1), ("narrative_words", 1), ("tabular_rows", 1), ("overlap", 0.0)])
def test_the_smallest_values(name, value):
    assert len(variants(BASE, {name: [value]})) == 2


# ---------- tune ----------

WORDS = " ".join(f"word{i}" for i in range(60))
TEXTS = {"a.txt": WORDS + " the rent is high", "b.txt": "the cat is called Moka", "c.txt": "the rent of the car"}


def doc(path):
    return Document(Path(path), "root_0", ".txt", TEXTS[path], 0.0, "prose", "ok", "sha")


def query(qid, text, path, answer):
    start = TEXTS[path].index(answer)
    return Query(qid, "t" + qid, "prose", "dev", text, [GoldSpan(Path(path), start, start + len(answer), answer, "sha")], "me")


DOCS = [doc(path) for path in TEXTS]
QUERIES = [query("q1", "rent", "a.txt", "rent"), query("q2", "Moka", "b.txt", "Moka")]


def small(**settings):
    return variants(BASE, settings)


def run(found, **more):
    return tune(found, QUERIES, DOCS, ["bm25"], [False], **more)


def test_one_row_for_each_setting_question_and_way():
    rows = run(small(pool_size=[20]))
    assert [(r["setting"], r["qid"], r["mode"], r["rerank"]) for r in rows] == [
        ("yaml", "q1", "bm25", 0), ("yaml", "q2", "bm25", 0), ("pool_size=20", "q1", "bm25", 0), ("pool_size=20", "q2", "bm25", 0)]
    assert {r["rr"] for r in rows if r["qid"] == "q2"} == {1.0}


# chunks and indexes take minutes on real files: they are made again only when the chunk settings change
def test_built_again_only_for_new_chunks(monkeypatch):
    made = []
    real = module.build
    monkeypatch.setattr(module, "build", lambda config, *more: made.append(config.chunking) or real(config, *more))
    run(small(pool_size=[20, 50], rrf_k=[10], narrative_words=[10], overlap=[0.0]))
    assert [(c.narrative_words, c.overlap) for c in made] == [(400, 0.2), (10, 0.2), (400, 0.0)]


# smaller chunks, so a smaller average, and the text of the answer is in a chunk of its own
def test_the_new_chunks_are_really_used():
    rows = run(small(narrative_words=[10]))
    length = {r["setting"]: r["chunk_chars"] for r in rows}
    assert length["yaml"] == round(sum(map(len, TEXTS.values())) / 3)
    assert length["narrative_words=10"] < length["yaml"]


# the places of the right chunks are new too: the old ids would make every answer look lost
def test_the_right_chunks_are_found_again():
    rows = run(small(narrative_words=[10]))
    assert all(r["recall"] == 1 and r["pool_rank"] is not None for r in rows if r["qid"] == "q1")
    assert len([r for r in rows if r["qid"] == "q1"]) == 2


# as in alfa search: the reranker reads the name of the file too
def test_the_reranker_reads_the_whole_text():
    class Fake:
        texts: list = []

        def score(self, question, texts):
            Fake.texts += texts
            return [0.0] * len(texts)

    tune(small(), QUERIES, DOCS, ["bm25"], [True], reranker=Fake())
    assert Fake.texts and all(text.startswith("File: ") for text in Fake.texts)


class Recorder:
    seen: list = []

    def __init__(self, config, index, vectors, embedder, reranker, texts):
        Recorder.seen.append(config)
        self.real = module_retriever(config, index, vectors, embedder, reranker, texts)

    def search(self, *args):
        return self.real.search(*args)


module_retriever = module.Retriever


def test_the_retriever_gets_the_setting(monkeypatch):
    Recorder.seen = []
    monkeypatch.setattr(module, "Retriever", Recorder)
    run(small(pool_size=[20], rrf_k=[10]))
    assert [(c.pool_size, c.rrf_k, c.rerank) for c in Recorder.seen] == [(30, 60, False), (20, 60, False), (30, 10, False)]


# the metrics look at the first K, whatever the yaml shows to the user
def test_the_top_k_of_the_yaml_does_not_matter(monkeypatch):
    Recorder.seen = []
    monkeypatch.setattr(module, "Retriever", Recorder)
    config = replace(BASE, retrieval=RetrievalConfig(top_k=1, pool_size=2))
    run([("yaml", config)])
    assert (Recorder.seen[0].top_k, Recorder.seen[0].pool_size) == (K, K)


def test_progress_counts_settings():
    seen = []
    run(small(pool_size=[20, 50]), progress=lambda *numbers: seen.append(numbers))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_answers_of_an_older_text_stop_it():
    lost = replace(QUERIES[0], gold=[GoldSpan(Path("gone.txt"), 0, 4, "rent", "sha")])
    with pytest.raises(ValueError, match="q1"):
        tune(small(), [lost], DOCS, ["bm25"], [False])


# ---------- change ----------

def row(qid, topic, rr, setting="yaml", mode="bm25", rerank=0, chars=100):
    return {"setting": setting, "chunk_chars": chars, "qid": qid, "topic_id": topic, "mode": mode, "rerank": rerank, "rr": rr}


# each question counts once, with the average of its ways; the draws take whole topics
def test_change_by_hand():
    base = [row(f"q{i}", f"t{i // 2}", 0.5, mode=mode) for i in range(10) for mode in ("bm25", "dense")]
    new = [row(f"q{i}", f"t{i // 2}", 1.0 if mode == "bm25" and i < 4 else 0.5, mode=mode) for i in range(10) for mode in ("bm25", "dense")]
    wanted = bootstrap({"t0": [0.25, 0.25], "t1": [0.25, 0.25], "t2": [0.0, 0.0], "t3": [0.0, 0.0], "t4": [0.0, 0.0]}, SEED)
    found = change(new, base)
    assert found is not None
    assert (found["mean"], found["low"], found["high"]) == pytest.approx(wanted)
    assert found["mean"] == pytest.approx(0.1)


def test_the_order_of_the_rows_does_not_matter():
    base = [row(f"q{i}", f"t{i}", i / 10) for i in range(6)]
    assert change(base[::-1], base) == {"mean": 0.0, "low": 0.0, "high": 0.0}


def test_few_topics_have_no_range():
    few = [row(f"q{i}", f"t{i}", 1.0) for i in range(MIN_TOPICS - 1)]
    assert change(few, few) is None
    enough = [*few, row("q9", "t9", 1.0)]
    assert change(enough, enough) is not None


# ---------- print_tuning ----------

def test_the_table(capsys):
    rows = [row(f"q{i}", f"t{i}", 0.5, mode=mode, rerank=r) for i in range(6) for mode, r in (("bm25", 0), ("dense", 1))]
    rows += [row(f"q{i}", f"t{i}", 0.75 if r else 0.5, "rrf_k=10", mode, r, 88) for i in range(6) for mode, r in (("bm25", 0), ("dense", 1))]
    print_tuning(rows)
    lines = capsys.readouterr().out.splitlines()
    assert "dev, 6 questions" in lines[0]
    assert re.split(r"\s{2,}", lines[1].strip()) == ["setting", "chars", "bm25", "dense+rerank", "average", "minus the yaml"]
    assert lines[2].split() == ["yaml", "100", "0.500", "0.500", "0.500", "-"]
    assert lines[3].split() == ["rrf_k=10", "88", "0.500", "0.750", "0.625", "+0.125", "(+0.125", "to", "+0.125)"]


# with few topics the averages are there, only the range is missing
def test_the_table_with_few_topics(capsys):
    print_tuning([row("q1", "t1", 1.0), row("q1", "t1", 0.5, "rrf_k=10")])
    assert capsys.readouterr().out.splitlines()[3].split() == ["rrf_k=10", "100", "0.500", "0.500", "-"]
