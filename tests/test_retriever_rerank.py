"""Tests for the Retriever with a reranker (D149, R5β).

The same small corpus as test_retriever.py. The fake reranker gives hand-picked
scores and remembers every call. No model, no GPU.
"""
import copy
import time

import numpy as np
import pytest

from rag_fs.config import ModelsConfig
from rag_fs.index.greeklish import greek_question
from rag_fs.index.store import SearchIndex
from rag_fs.index.vectors import VectorIndex
from rag_fs.retrieve.rerank import Reranker
from rag_fs.retrieve.retriever import Retriever
from test_retriever import CHUNKS, CORPUS, FakeEmbedder, Spy, config, ids

MODES = ["bm25", "dense", "hybrid"]
TEXTS = {c.chunk_id: c.index_text for c in CHUNKS}
ID_OF = {text: chunk_id for chunk_id, text in TEXTS.items()}

CAT, DOG, CAR = "notes/cats.txt#0-26", "notes/cats.txt#27-47", "notes/cars.txt#0-19"
TRAIN, FOOD = "notes/trains.txt#0-23", "notes/food.md#0-17"
GREEK, TOOL = "greek/γάτα.txt#0-27", "bin/tool.class#0-0"


class FakeReranker:
    """chunk_id -> score; every other chunk gets `rest`. Remembers the calls."""

    def __init__(self, scores=None, rest=-9.0, sleep=0.0):
        self.scores = scores or {}
        self.rest = rest
        self.sleep = sleep
        self.calls = []

    def score(self, question, texts):
        assert isinstance(texts, (list, tuple)), "the reranker needs a list, not a generator"
        self.calls.append((question, list(texts)))
        if self.sleep:
            time.sleep(self.sleep)
        return [float(self.scores.get(ID_OF.get(t), self.rest)) for t in texts]


class NoReranker:
    def score(self, question, texts):
        raise AssertionError("the reranker must not be used")


@pytest.fixture(scope="module")
def index():
    return SearchIndex.build(CHUNKS)


@pytest.fixture(scope="module")
def vectors():
    return VectorIndex.build(CHUNKS, np.array([row[4] for row in CORPUS], dtype=np.float32))


def make(index, vectors, reranker, texts=TEXTS, **changes):
    changes.setdefault("rerank", True)
    return Retriever(config(**changes), index, vectors, FakeEmbedder(), reranker, texts)


def plain(index, vectors, **changes):
    return Retriever(config(**changes), index, vectors, FakeEmbedder())


# ---------- what the reranker gets ----------

@pytest.mark.parametrize("mode", MODES)
def test_reads_the_whole_pool_in_one_call(index, vectors, mode):
    reranker = FakeReranker()
    result = make(index, vectors, reranker, top_k=1).search("cat", mode=mode)
    assert len(reranker.calls) == 1
    question, texts = reranker.calls[0]
    assert question == "cat"
    assert texts == [TEXTS[i] for i in ids(result.pool)]
    assert len(texts) > 1


def test_reads_index_text_with_the_file_name(index, vectors):
    reranker = FakeReranker()
    make(index, vectors, reranker).search("pizza", mode="bm25")
    assert reranker.calls[0][1][0] == "File: notes/food.md\npizza with cheese"


@pytest.mark.parametrize("mode", MODES)
def test_greeklish_question_is_given_in_greek(index, vectors, mode):
    # like the embedder: the model knows Greek, not greeklish
    reranker = FakeReranker()
    result = make(index, vectors, reranker).search("gata kanape", mode=mode)
    greek = greek_question("gata kanape", index.lookup)
    assert greek != "gata kanape"
    assert reranker.calls[0][0] == greek
    assert result.question == "gata kanape"


def test_bm25_and_dense_questions_do_not_change(index, vectors):
    spy, embedder = Spy(index), FakeEmbedder()
    Retriever(config(rerank=True), spy, vectors, embedder, FakeReranker(), TEXTS).search("gata kanape")
    assert spy.queries == ["gata kanape"]
    assert embedder.calls == [greek_question("gata kanape", index.lookup)]


@pytest.mark.parametrize("size", [1, 2, 3])
def test_reads_only_the_pool(index, vectors, size):
    reranker = FakeReranker()
    result = make(index, vectors, reranker, pool_size=size).search("cat", mode="hybrid")
    assert len(reranker.calls[0][1]) == len(result.pool) == size


# ---------- final ----------

@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_final_is_in_the_order_of_the_reranker(index, vectors, mode):
    reranker = FakeReranker({FOOD: 7.5, TRAIN: 3.0, CAT: -1.0})
    result = make(index, vectors, reranker, top_k=3).search("cat", mode=mode)
    assert ids(result.final) == [FOOD, TRAIN, CAT]


def test_bm25_final_is_in_the_order_of_the_reranker(index, vectors):
    before = plain(index, vectors).search("cat", mode="bm25")
    assert len(before.pool) == 2
    last = before.pool[-1].chunk_id
    result = make(index, vectors, FakeReranker({last: 1.0})).search("cat", mode="bm25")
    assert ids(result.final) == ids(before.pool)[::-1]


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_the_last_of_the_pool_can_become_first(index, vectors, mode):
    # the reason the reranker exists: the right chunk was found but was not in the top k
    before = plain(index, vectors, top_k=2).search("cat", mode=mode)
    last = before.pool[-1].chunk_id
    assert last not in ids(before.final)
    result = make(index, vectors, FakeReranker({last: 4.0}), top_k=2).search("cat", mode=mode)
    assert result.final[0].chunk_id == last
    assert len(result.final) == 2


def test_negative_scores_are_sorted_too(index, vectors):
    reranker = FakeReranker({CAR: -0.5, DOG: -2.0, TOOL: -8.0})
    result = make(index, vectors, reranker, top_k=3).search("cat", mode="dense")
    assert ids(result.final) == [CAR, DOG, TOOL]


def test_same_score_goes_by_chunk_id(index, vectors):
    result = make(index, vectors, FakeReranker(rest=1.0), top_k=100).search("cat", mode="dense")
    assert ids(result.final) == sorted(ids(result.pool))
    assert ids(result.final) != ids(result.pool)


def test_same_score_only_for_some(index, vectors):
    reranker = FakeReranker({TRAIN: 2.0, CAR: 2.0, FOOD: 5.0})
    result = make(index, vectors, reranker, top_k=3).search("cat", mode="dense")
    assert ids(result.final) == [FOOD, CAR, TRAIN]


@pytest.mark.parametrize("top_k", [1, 2, 5, 7, 100])
def test_final_has_top_k(index, vectors, top_k):
    result = make(index, vectors, FakeReranker(), top_k=top_k).search("cat", mode="dense")
    assert len(result.pool) == len(CHUNKS)
    assert len(result.final) == min(top_k, len(CHUNKS))


# ---------- pool ----------

@pytest.mark.parametrize("mode", MODES)
def test_pool_stays_as_the_mode_gave_it(index, vectors, mode):
    # the evaluation compares the pool (before) with the final (after)
    reranker = FakeReranker({TOOL: 9.0, DOG: 5.0})
    before = plain(index, vectors).search("cat", mode=mode)
    after = make(index, vectors, reranker).search("cat", mode=mode)
    fields = lambda hits: [(h.chunk_id, h.file_path, h.score, h.bm25_rank, h.dense_rank) for h in hits]
    assert fields(after.pool) == fields(before.pool)


@pytest.mark.parametrize("mode", MODES)
def test_every_hit_of_the_pool_has_its_own_score(index, vectors, mode):
    scores = {chunk_id: float(place) - 3.5 for place, chunk_id in enumerate(sorted(TEXTS))}
    result = make(index, vectors, FakeReranker(scores), top_k=1).search("cat", mode=mode)
    assert {h.chunk_id: h.rerank_score for h in result.pool} == {i: scores[i] for i in ids(result.pool)}


def test_final_hits_keep_everything(index, vectors):
    result = make(index, vectors, FakeReranker({FOOD: 2.0})).search("cat", mode="hybrid")
    pool = {h.chunk_id: h for h in result.pool}
    for hit in result.final:
        assert hit == pool[hit.chunk_id]
        assert hit.rerank_score is not None


def test_zero_is_a_score(index, vectors):
    result = make(index, vectors, FakeReranker({CAT: 0.0}), top_k=1).search("cat", mode="dense")
    assert ids(result.final) == [CAT]
    assert result.final[0].rerank_score == 0.0


# ---------- without reranking ----------

@pytest.mark.parametrize("mode", MODES)
def test_rerank_off_in_config(index, vectors, mode):
    result = make(index, vectors, NoReranker(), rerank=False, top_k=2).search("cat", mode=mode)
    assert result.final == result.pool[:2]
    assert all(h.rerank_score is None for h in result.pool)
    assert "rerank" not in result.timings


@pytest.mark.parametrize("mode", MODES)
def test_no_reranker_given(index, vectors, mode):
    result = make(index, vectors, None, top_k=2).search("cat", mode=mode)
    assert result.final == result.pool[:2]
    assert all(h.rerank_score is None for h in result.pool)
    assert "rerank" not in result.timings


def test_reranker_without_texts_is_an_error(index, vectors):
    # it is said when the retriever is made, not at the first question
    with pytest.raises(ValueError, match="texts"):
        make(index, vectors, FakeReranker(), texts=None)


def test_texts_are_not_needed_when_rerank_is_off(index, vectors):
    make(index, vectors, FakeReranker(), texts=None, rerank=False).search("cat")


def test_a_chunk_without_text_is_not_hidden(index, vectors):
    # old texts with a new index: better an error than a wrong score
    texts = {i: t for i, t in TEXTS.items() if i != CAT}
    with pytest.raises(KeyError):
        make(index, vectors, FakeReranker(), texts=texts).search("cat", mode="dense")


# ---------- edges ----------

def test_nothing_found(index, vectors):
    result = make(index, vectors, FakeReranker()).search("qqqxxzzv", mode="bm25")
    assert result.pool == [] and result.final == []


@pytest.mark.parametrize("question", ["", "   "])
def test_blank_question_never_reaches_the_reranker(index, vectors, question):
    with pytest.raises(ValueError):
        make(index, vectors, NoReranker()).search(question)


def test_two_questions_do_not_mix(index, vectors):
    reranker = FakeReranker({FOOD: 1.0})
    retriever = make(index, vectors, reranker)
    first = retriever.search("cat", mode="dense")
    saved = copy.deepcopy(first)
    reranker.scores = {CAR: 3.0}
    second = retriever.search("cat", mode="dense")
    assert first == saved
    assert second.final[0].chunk_id == CAR
    assert [q for q, _ in reranker.calls] == ["cat", "cat"]


def test_texts_are_not_changed(index, vectors):
    texts = dict(TEXTS)
    make(index, vectors, FakeReranker(), texts=texts).search("cat")
    assert texts == TEXTS


# ---------- timings ----------

@pytest.mark.parametrize("mode,stages", [("bm25", {"bm25"}), ("dense", {"embed_query", "dense"}),
                                         ("hybrid", {"bm25", "embed_query", "dense", "fusion"})])
def test_timings_have_rerank(index, vectors, mode, stages):
    result = make(index, vectors, FakeReranker()).search("cat", mode=mode)
    assert set(result.timings) == stages | {"rerank", "total"}


def test_rerank_time_goes_to_rerank_and_total(index, vectors):
    result = make(index, vectors, FakeReranker(sleep=0.05)).search("cat", mode="hybrid")
    assert result.timings["rerank"] >= 50
    assert result.timings["total"] >= result.timings["rerank"]
    assert all(result.timings[s] < 50 for s in ("bm25", "embed_query", "dense", "fusion"))


# ---------- with the real Reranker class ----------

def test_with_the_real_reranker_class(index, vectors):
    class Model:
        max_seq_length = 512
        device = "cpu"

        def predict(self, pairs, **_):
            return np.array([[float("pizza" in text)] for _, text in pairs], dtype=np.float32)

    reranker = Reranker(ModelsConfig(reranker="fake/model"), loader=lambda name, device: Model())
    result = make(index, vectors, reranker, top_k=1).search("cat", mode="hybrid")
    assert ids(result.final) == [FOOD]
    assert result.final[0].rerank_score == 1.0
