"""Is the difference of two ways to search real, or luck? Counted from the csv of alfa eval.

A way is (mode, rerank), for example ("hybrid", 1).

load_rows(path) -> list of dict               the csv, with numbers as numbers and an empty number as None
differences(rows, metric, a, b, found_only=False) -> dict topic_id -> list of numbers
                                              metric of a minus metric of b, for every question
mcnemar(diffs) -> p                           for yes/no metrics, diffs is a list of 1, 0, -1
wilcoxon_test(diffs) -> p                     for metrics with decimals
bootstrap(by_topic, seed) -> (mean, low, high)              the mean difference and its 95% range
interaction(first, second, seed) -> (mean, low, high)       mean of first minus mean of second, and its 95% range
holm(ps) -> list of p, in the same order
"""
import random
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as scipy_stats

from helpers.cases import cases
from rag_fs.config import Config
from rag_fs.eval.rows import result_row
from rag_fs.eval.run import save_run
from rag_fs.eval.stats import bootstrap, differences, holm, interaction, load_rows, mcnemar, wilcoxon_test
from rag_fs.models import Hit, Query, RetrievalResult

BM25, HYBRID, RERANK = ("bm25", 0), ("hybrid", 0), ("hybrid", 1)


def row(qid, way, rr=0.0, topic="t01", recall=1, **more):
    return {"qid": qid, "topic_id": topic, "mode": way[0], "rerank": way[1], "recall": recall, "rr": rr} | more


# ---------- load_rows ----------

@pytest.fixture
def saved(tmp_path):
    query = Query("q001", "t01", "prose", "dev", "?", [], "me", language="en")
    def one(ids, timings):
        hits = [Hit(id, Path("a"), 1.0) for id in ids]
        return result_row(query, {"b"}, RetrievalResult("?", "bm25", hits, hits, timings), "naive")
    rows = [one("ab", {"bm25": 1.5, "total": 2.0}), one("xy", {"bm25": 1.0, "rerank": 3.0, "total": 4.0})]
    return rows, save_run(rows, Config(), tmp_path, "try", [])


def test_the_rows_come_back_as_they_were(saved):
    rows, path = saved
    loaded = load_rows(path)
    for before, after in zip(rows, loaded, strict=True):
        assert list(after) == list(before)
        # no key term: the csv cannot say if a text was None or empty
        assert {k: v for k, v in after.items() if k != "key_term_loc"} == {k: v for k, v in before.items() if k != "key_term_loc"}
        assert not after["key_term_loc"]


def test_numbers_are_numbers_and_text_is_text(saved):
    first, second = load_rows(saved[1])
    assert first["rr"] + 1 == 1.5 and first["ms_total"] == 2.0
    assert first["ms_rerank"] is None and second["final_rank"] is None
    assert (first["mode"], first["rerank"]) == BM25 and first["qid"] == "q001"


# ---------- differences ----------

def test_the_first_minus_the_second():
    rows = [row("q1", HYBRID, 1.0), row("q1", BM25, 0.25)]
    assert differences(rows, "rr", HYBRID, BM25) == {"t01": [0.75]}
    assert differences(rows, "rr", BM25, HYBRID) == {"t01": [-0.75]}


# the same question in both, whatever the order of the lines
def test_pairs_by_question_and_groups_by_topic():
    rows = [row("q1", BM25, 0.5), row("q2", BM25, 1.0), row("q3", BM25, 0.0, "t02"),
            row("q3", HYBRID, 1.0, "t02"), row("q2", HYBRID, 1.0), row("q1", HYBRID, 0.75)]
    found = differences(rows, "rr", HYBRID, BM25)
    assert {topic: sorted(diffs) for topic, diffs in found.items()} == {"t01": [0.0, 0.25], "t02": [1.0]}


def test_with_and_without_reranker_are_two_ways():
    rows = [row("q1", HYBRID, 0.5), row("q1", RERANK, 1.0), row("q1", BM25, 0.0)]
    assert differences(rows, "rr", RERANK, HYBRID) == {"t01": [0.5]}


def test_any_column_with_numbers():
    rows = [row("q1", HYBRID, hit_1=1, ms_total=30.0), row("q1", BM25, hit_1=0, ms_total=2.0)]
    assert differences(rows, "hit_1", HYBRID, BM25) == {"t01": [1]}
    assert differences(rows, "ms_total", HYBRID, BM25) == {"t01": [28.0]}


# the conditional MRR: only where both had a right chunk in the pool. A topic with nothing left is not there
def test_found_only():
    rows = [row("q1", HYBRID, 1.0), row("q1", BM25, 0.5),
            row("q2", HYBRID, 1.0), row("q2", BM25, 0.0, recall=0),
            row("q3", HYBRID, 0.0, recall=0), row("q3", BM25, 1.0),
            row("q4", HYBRID, 1.0, "t02"), row("q4", BM25, 0.0, "t02", recall=0)]
    assert differences(rows, "rr", HYBRID, BM25, found_only=True) == {"t01": [0.5]}
    assert sum(map(len, differences(rows, "rr", HYBRID, BM25).values())) == 4


# a missing half would make the two averages about other questions
@cases("missing", {"in the first": HYBRID, "in the second": BM25})
def test_a_question_that_one_of_them_did_not_answer(missing):
    rows = [row(qid, way) for qid in ("q1", "q2") for way in (HYBRID, BM25) if (qid, way) != ("q2", missing)]
    with pytest.raises(ValueError, match="q2"):
        differences(rows, "rr", HYBRID, BM25)


def test_a_way_that_did_not_run():
    with pytest.raises(ValueError):
        differences([row("q1", BM25), row("q1", HYBRID)], "rr", RERANK, ("dense", 0))


# ---------- mcnemar ----------

# wins, losses, p counted by hand: 2 * (ways to have so few losses) / 2^n
@cases("wins, losses, p", {
    "8 against 2": (8, 2, 2 * (1 + 10 + 45) / 1024),
    "2 against 8": (2, 8, 2 * (1 + 10 + 45) / 1024),
    "10 against 0": (10, 0, 2 / 1024),
    "5 against 5": (5, 5, 1.0),
    "1 against 0": (1, 0, 1.0),
    "never different": (0, 0, 1.0),
})
def test_mcnemar(wins, losses, p):
    assert mcnemar([1] * wins + [-1] * losses) == pytest.approx(p)


def test_mcnemar_does_not_look_at_the_same_answers():
    assert mcnemar([1] * 8 + [-1] * 2 + [0] * 500) == pytest.approx(mcnemar([1] * 8 + [-1] * 2))


# ---------- wilcoxon_test ----------

def test_wilcoxon_by_hand():
    # 6 differences, all up: only 2 of the 2^6 ways of signs are so one-sided
    assert wilcoxon_test([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) == pytest.approx(2 / 64)


def test_wilcoxon_counts_how_big_the_difference_is():
    small_losses = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, -0.1, -0.2]
    big_losses = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.8, -0.9]
    assert wilcoxon_test(small_losses) < wilcoxon_test(big_losses)


def test_wilcoxon_same_p_in_the_other_direction():
    diffs = [0.5, 0.25, -0.1, 0.75, 0.3]
    assert wilcoxon_test(diffs) == pytest.approx(wilcoxon_test([-d for d in diffs]))


# no difference anywhere is no proof of a difference: 1, never nan and never an error
@cases("diffs", {"all the same": [0.0] * 20, "one": [0.0], "none": []})
def test_wilcoxon_with_no_difference(diffs):
    assert wilcoxon_test(diffs) == 1.0


# ---------- bootstrap ----------

def many(n, each=1, seed=1):
    """n topics with `each` equal questions"""
    rng = random.Random(seed)
    return {f"t{i}": [rng.gauss(0.2, 1)] * each for i in range(n)}


def test_the_mean_is_of_the_questions_not_of_the_topics():
    mean, _, _ = bootstrap({"t1": [1.0, 1.0, 1.0], "t2": [0.0]}, 14)
    assert mean == pytest.approx(0.75)


def test_always_the_same_difference():
    assert bootstrap({"t1": [0.25, 0.25], "t2": [0.25], "t3": [0.25]}, 14) == pytest.approx((0.25, 0.25, 0.25))


def test_the_same_seed_gives_the_same_range():
    assert bootstrap(many(20), 14) == bootstrap(many(20), 14)
    assert bootstrap(many(20), 14)[1:] != bootstrap(many(20), 15)[1:]


# one question per topic is the ordinary bootstrap: scipy must agree
def test_the_range_is_the_one_of_scipy():
    data = many(60)
    values = [diffs[0] for diffs in data.values()]
    theirs = scipy_stats.bootstrap((values,), np.mean, method="percentile", rng=np.random.default_rng(3)).confidence_interval
    mean, low, high = bootstrap(data, 14)
    assert mean == pytest.approx(np.mean(values))
    assert (low, high) == pytest.approx((theirs.low, theirs.high), abs=0.03)


# questions of a topic are alike: ten copies of every question are not ten times more proof
def test_topics_are_drawn_not_questions():
    _, low, high = bootstrap(many(30, each=1), 14)
    _, low10, high10 = bootstrap(many(30, each=10), 14)
    assert (low10, high10) == pytest.approx((low, high), abs=0.05)


# topics with more questions weigh more, also inside every draw
def test_topics_of_other_sizes():
    # draws of 2: (t1,t1)=1  (t2,t2)=0  one of each=0.75, never 0.5
    _, low, high = bootstrap({"t1": [1.0] * 3, "t2": [0.0]}, 14)
    assert (low, high) == pytest.approx((0.0, 1.0))
    data = {f"a{i}": [1.0] * 9 for i in range(50)} | {f"b{i}": [0.0] for i in range(50)}
    mean, low, high = bootstrap(data, 14)
    assert mean == pytest.approx(0.9) and 0.8 < low < 0.9 < high < 0.97


def test_plain_numbers_come_back():
    assert all(isinstance(value, float) for value in bootstrap(many(5), 14) + interaction(many(5), many(5, seed=2), 14))


# ---------- interaction ----------

def test_the_mean_of_the_first_minus_the_second():
    first = {"t1": [0.5], "t2": [0.5, 0.5]}
    second = {"t1": [0.1], "t2": [0.1], "t3": [0.1]}
    assert interaction(first, second, 14) == pytest.approx((0.4, 0.4, 0.4))


# the same topics are drawn for both: what a topic adds to both sides goes away
def test_one_draw_of_topics_for_both():
    first = many(30)
    second = {topic: [value - 0.3 for value in diffs] for topic, diffs in first.items()}
    assert interaction(first, second, 14) == pytest.approx((0.3, 0.3, 0.3))


# with few topics a draw can have none of one type: it is left out, it does not become 0 or nan
def test_a_draw_with_nothing_on_one_side():
    assert interaction({"t1": [1.0]}, {"t2": [0.0]}, 14) == pytest.approx((1.0, 1.0, 1.0))


def test_topics_that_only_one_side_has():
    first, second = many(40), {f"x{i}": diffs for i, diffs in enumerate(many(40, seed=2).values())}
    mean, low, high = interaction(first, second, 14)
    assert mean == pytest.approx(bootstrap(first, 14)[0] - bootstrap(second, 14)[0])
    assert low < mean < high
    assert interaction(first, second, 14) == (mean, low, high)


# ---------- holm ----------

@cases("ps, expected", {
    "by hand": ([0.01, 0.04, 0.03], [0.03, 0.06, 0.06]),         # 0.01*3, 0.03*2, then 0.04*1 cannot be less than 0.06
    "one": ([0.04], [0.04]),
    "none": ([], []),
    "never over 1": ([0.5, 0.6, 0.9], [1.0, 1.0, 1.0]),
    "the same twice": ([0.02, 0.02], [0.04, 0.04]),
    "already in order": ([0.001, 0.02, 0.5], [0.003, 0.04, 0.5]),
    "from the biggest": ([0.5, 0.02, 0.001], [0.5, 0.04, 0.003]),
})
def test_holm(ps, expected):
    before = list(ps)
    assert holm(ps) == pytest.approx(expected)
    assert ps == before

def test_wilcoxon_does_not_see_rounding_noise_as_a_difference():
    # 1/2-1/3 and 1/3-1/6 are the same number, but floats give two
    assert 1/2-1/3!=1/3-1/6
    noisy=[1/2-1/3,1/2-1/3,-(1/3-1/6),0.5,0.5,1.0]
    clean=[1/6,1/6,-1/6,0.5,0.5,1.0]
    assert wilcoxon_test(noisy)==pytest.approx(wilcoxon_test(clean),abs=1e-12)

def test_wilcoxon_counts_small_real_differences():
    # 6 questions, all a little better: 2 of the 64 possible sign patterns are so extreme
    assert wilcoxon_test([0.001,0.002,0.003,0.004,0.005,0.006])==pytest.approx(2/64)
