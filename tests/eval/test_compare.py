"""The tables that compare the ways to search, from the rows of alfa eval.

A way is (mode, rerank). parts is a dict: name of a group of questions -> its rows.

ways(rows, metric) -> list of ways            recall only without the reranker: the pool is the same with it
pairs(rows, metric) -> list of (a, b)         the comparisons that the rows can answer
split_by(rows, column) -> parts               types in the order of label, the rest by name, rows with no value left out
means(parts, metric) -> list of dict          way, group, questions, mean, low, high
compare(parts, metric) -> list of dict        group, a, b, questions, higher, lower, mean, low, high, p, p_holm
between(parts, metric) -> list of dict        first, second, what, mean, low, high: is the number bigger in the first group?
Fewer than MIN_TOPICS topics: no line at all.
"""
import random
from statistics import mean

import pytest

from rag_fs.eval.compare import METRICS, MIN_TOPICS, SEED, between, compare, means, pairs, print_comparison, split_by, ways
from rag_fs.eval.rows import K, result_row
from rag_fs.eval.stats import bootstrap, holm, interaction, mcnemar, wilcoxon_test
from rag_fs.models import Hit, Query, RetrievalResult

BM25, DENSE, HYBRID = ("bm25", 0), ("dense", 0), ("hybrid", 0)
BM25_R, DENSE_R, HYBRID_R = ("bm25", 1), ("dense", 1), ("hybrid", 1)
ALL = [BM25, BM25_R, DENSE, DENSE_R, HYBRID, HYBRID_R]


def row(qid, way, rr=0.0, topic=None, kind="prose", recall=1, **more):
    return {"qid": qid, "topic_id": topic or "t" + qid, "evidence_type": kind, "language": "en", "key_term_loc": "",
            "mode": way[0], "rerank": float(way[1]), "recall": recall, "rr": rr, "hit_1": float(rr == 1), "hit_5": float(rr > 0),
            "ndcg": rr, "ms_total": 10.0} | more


# one topic for each number of a, b has the other numbers
def two_ways(first, second, a=HYBRID, b=BM25, kind="prose", start=0, **more):
    rows = []
    for i, (x, y) in enumerate(zip(first, second, strict=True), start=start):
        rows += [row(f"{i:03}", b, y, kind=kind, **more), row(f"{i:03}", a, x, kind=kind, **more)]
    return rows


# ---------- which ways and which comparisons ----------

def test_the_metrics_look_at_columns_of_the_csv():
    query = Query("q001", "t01", "prose", "dev", "?", [], "me", language="en")
    hits = [Hit("a", "a", 1.0)]
    columns = result_row(query, {"a"}, RetrievalResult("?", "bm25", hits, hits, {"total": 1.0}), "naive")
    assert {column for column, _, _ in METRICS.values()} <= set(columns)
    assert f"hit@{K}" in METRICS


# yes/no metrics with mcnemar, decimals with wilcoxon, no test for the time (plan, step 13)
def test_every_metric_has_the_right_test():
    tests = {name: test for name, (_, test, _) in METRICS.items()}
    assert tests == {"recall": mcnemar, "hit@1": mcnemar, "hit@5": mcnemar, "mrr": wilcoxon_test,
                     "mrr-found": wilcoxon_test, "ndcg": wilcoxon_test, "ms": None}


def test_all_the_comparisons_of_a_full_run():
    rows = [row("1", way) for way in ALL]
    assert ways(rows, "mrr") == ALL
    assert set(pairs(rows, "mrr")) == {
        (HYBRID, BM25), (HYBRID, DENSE), (BM25, DENSE), (HYBRID_R, BM25_R), (HYBRID_R, DENSE_R), (BM25_R, DENSE_R),
        (BM25_R, BM25), (DENSE_R, DENSE), (HYBRID_R, HYBRID)}
    assert len(pairs(rows, "mrr")) == 9


# the reranker does not change which chunks are in the pool: the same comparison twice would only make holm stricter
def test_recall_has_no_reranker():
    rows = [row("1", way) for way in ALL]
    assert ways(rows, "recall") == [BM25, DENSE, HYBRID]
    assert set(pairs(rows, "recall")) == {(HYBRID, BM25), (HYBRID, DENSE), (BM25, DENSE)}


def test_recall_when_everything_ran_with_the_reranker():
    rows = [row("1", way) for way in (BM25_R, HYBRID_R)]
    assert ways(rows, "recall") == [BM25_R, HYBRID_R] and pairs(rows, "recall") == [(HYBRID_R, BM25_R)]


@pytest.mark.parametrize("found, wanted", [([BM25], []), ([BM25, DENSE_R], []), ([DENSE, DENSE_R], [(DENSE_R, DENSE)])])
def test_only_comparisons_that_ran(found, wanted):
    assert pairs([row("1", way) for way in found], "mrr") == wanted


# ---------- the groups ----------

def test_types_in_the_order_of_label():
    rows = [row(str(i), BM25, kind=kind) for i, kind in enumerate(["standalone", "structured", "lexical", "prose", "lexical"])]
    parts = split_by(rows, "evidence_type")
    assert list(parts) == ["prose", "lexical", "structured", "standalone"]
    assert [r["qid"] for r in parts["lexical"]] == ["2", "4"]


def test_other_columns_by_name_without_the_empty():
    rows = [row("1", BM25, key_term_loc="path"), row("2", BM25), row("3", BM25, key_term_loc="content"), row("4", BM25, key_term_loc=None)]
    assert list(split_by(rows, "key_term_loc")) == ["content", "path"]


# ---------- the averages ----------

def test_means_of_every_way_and_group():
    parts = {"all": two_ways([1, 1, 1, 0.5, 0], [0.5, 0, 0, 0, 0])}
    lines = means(parts, "mrr")
    assert [(l["way"], l["group"], l["questions"]) for l in lines] == [(BM25, "all", 5), (HYBRID, "all", 5)]
    assert lines[0]["mean"] == pytest.approx(0.1) and lines[1]["mean"] == pytest.approx(0.7)
    for line in lines:
        assert line["low"] <= line["mean"] <= line["high"]


# the average is of the questions, and the topics are what is drawn
def test_means_use_the_topics():
    rows = [row("1", BM25, 1.0, "a"), row("2", BM25, 1.0, "a"), row("3", BM25, 0.0, "b"), row("4", BM25, 0.5, "c"),
            row("5", BM25, 0.0, "d"), row("6", BM25, 0.0, "e")]
    line, = means({"all": rows}, "mrr")
    wanted = bootstrap({"a": [1.0, 1.0], "b": [0.0], "c": [0.5], "d": [0.0], "e": [0.0]}, SEED)
    assert (line["mean"], line["low"], line["high"]) == pytest.approx(wanted)
    assert line["questions"] == 6


def test_mrr_found_leaves_out_what_this_way_did_not_find():
    rows = [row(str(i), BM25, 0.5) for i in range(5)] + [row("9", BM25, 0.0, recall=0)]
    assert means({"all": rows}, "mrr")[0]["questions"] == 6
    found, = means({"all": rows}, "mrr-found")
    assert (found["questions"], found["mean"]) == (5, 0.5)


def test_few_topics_give_no_line():
    assert MIN_TOPICS == 5
    few = [row(str(i), way, 0.5, f"t{i % (MIN_TOPICS - 1)}") for i in range(20) for way in (BM25, HYBRID)]
    enough = [row(str(i), way, 0.5, f"t{i % MIN_TOPICS}") for i in range(20) for way in (BM25, HYBRID)]
    assert means({"a": few}, "mrr") == [] and compare({"a": few}, "mrr") == [] and between({"a": few, "b": enough}, "mrr") == []
    assert between({"b": enough, "a": few}, "mrr") == []
    assert len(means({"a": enough}, "mrr")) == 2 and len(compare({"a": enough}, "mrr")) == 1


# ---------- one way against the other ----------

def test_compare_by_hand():
    line, = compare({"all": two_ways([1, 1, 1, 1, 1, 0.5, 0], [0, 0.5, 0, 0, 0, 1, 0])}, "mrr")
    assert (line["group"], line["a"], line["b"]) == ("all", HYBRID, BM25)
    assert (line["questions"], line["higher"], line["lower"]) == (7, 5, 1)
    assert line["mean"] == pytest.approx(4 / 7) and line["low"] <= line["mean"] <= line["high"]
    # one comparison: holm changes nothing
    assert line["p"] == line["p_holm"] == pytest.approx(wilcoxon_test([1, 0.5, 1, 1, 1, -0.5, 0]))


def test_yes_no_uses_mcnemar():
    line, = compare({"all": two_ways([1] * 8 + [0] * 2, [0] * 8 + [1] * 2)}, "hit@1")
    assert line["p"] == pytest.approx(0.109375) and line["mean"] == pytest.approx(0.6)


def test_the_time_has_a_range_but_no_test():
    rows = two_ways([1] * 5, [1] * 5)
    for r in rows:
        r["ms_total"] = 30.0 if r["mode"] == "hybrid" else 10.0
    line, = compare({"all": rows}, "ms")
    assert (line["mean"], line["low"], line["high"]) == (20, 20, 20) and line["higher"] == 5
    assert line["p"] is None and line["p_holm"] is None


def test_compare_mrr_found_needs_both():
    rows = two_ways([1] * 6, [0.5] * 6)
    rows[0]["recall"] = 0
    line, = compare({"all": rows}, "mrr-found")
    assert line["questions"] == 5


# holm counts every comparison of the table, of all the groups together
def test_holm_over_all_the_groups():
    rng = random.Random(3)
    rows = []
    for i in range(60):
        kind = ("prose", "lexical", "structured")[i % 3]
        rows += [row(str(i), way, rng.choice([0, 0.2, 0.25, 1 / 3, 0.5, 1]) if way != HYBRID_R else rng.choice([0.5, 1]), kind=kind) for way in ALL]
    lines = compare(split_by(rows, "evidence_type"), "mrr")
    assert len(lines) == 27
    assert [l["p_holm"] for l in lines] == pytest.approx(holm([l["p"] for l in lines]))
    assert any(l["p_holm"] > l["p"] for l in lines) and any(l["p_holm"] < 0.05 for l in lines)


def test_a_group_with_few_topics_does_not_count_in_holm():
    many = two_ways([1] * 8, [0] * 8)
    few = two_ways([1], [0], kind="standalone", start=50)
    with_few = compare(split_by(many + few, "evidence_type"), "mrr")
    assert with_few == compare({"prose": many}, "mrr")


def test_a_question_missing_from_one_way_stops():
    rows = two_ways([1] * 6, [0] * 6)
    with pytest.raises(ValueError, match="005"):
        compare({"all": rows[:-1]}, "mrr")


# ---------- one group against the other ----------

def test_between_by_hand():
    prose = two_ways([1] * 5, [0.5] * 5)
    lexical = two_ways([1] * 5, [0.8] * 5, kind="lexical", start=10)
    lines = between({"prose": prose, "lexical": lexical}, "mrr")
    assert [(l["first"], l["second"], l["what"]) for l in lines] == [
        ("prose", "lexical", "bm25"), ("prose", "lexical", "hybrid"), ("prose", "lexical", "hybrid vs bm25")]
    assert [l["mean"] for l in lines] == pytest.approx([-0.3, 0.0, 0.3])
    assert lines[2]["low"] == pytest.approx(0.3) and lines[2]["high"] == pytest.approx(0.3)


def test_between_draws_the_same_topics_for_both_groups():
    rng = random.Random(5)
    rows, first, second = [], {}, {}
    for t in range(9):
        for kind, by_topic in (("prose", first), ("lexical", second)):
            x, y = rng.random(), rng.random()
            by_topic[f"t{t}"] = [x - y]
            rows += [row(f"{t}{kind}", BM25, y, f"t{t}", kind), row(f"{t}{kind}", HYBRID, x, f"t{t}", kind)]
    line = between(split_by(rows, "evidence_type"), "mrr")[-1]
    assert (line["mean"], line["low"], line["high"]) == pytest.approx(interaction(first, second, SEED))


def test_between_every_two_groups():
    parts = {name: two_ways([1] * 5, [0] * 5, start=i * 10) for i, name in enumerate("abc")}
    assert list(dict.fromkeys((l["first"], l["second"]) for l in between(parts, "mrr"))) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_between_mrr_found():
    a = [row(str(i), BM25, 0.5) for i in range(5)] + [row("9", BM25, 0.0, recall=0)]
    b = [row(f"b{i}", BM25, 0.5) for i in range(5)]
    assert between({"a": a, "b": b}, "mrr-found")[0]["mean"] == 0
    assert between({"a": a, "b": b}, "mrr")[0]["mean"] < 0


# ---------- the same rows give the same tables, and the averages agree with eval ----------

def test_same_tables_every_time():
    rng = random.Random(1)
    rows = [row(str(i), way, rng.random(), f"t{i // 3:02}", ("prose", "lexical", "structured")[i % 3]) for i in range(45) for way in ALL]
    parts = {"all": rows}
    assert compare(parts, "mrr") == compare(parts, "mrr") and means(parts, "mrr") == means(parts, "mrr")
    for line in means(parts, "mrr"):
        assert line["mean"] == pytest.approx(mean(r["rr"] for r in rows if (r["mode"], r["rerank"]) == line["way"]))


# ---------- what is printed ----------

def printed(capsys, rows, metric="mrr", column="evidence_type"):
    print_comparison(rows, metric, column)
    return capsys.readouterr().out


def test_prints_the_three_tables(capsys):
    prose = two_ways([1] * 8, [0.5] * 8)
    lexical = two_ways([1] * 8, [0.75] * 8, kind="lexical", start=10)
    out = printed(capsys, prose + lexical)
    assert "0.625" in out and "+0.375" in out and "+0.250" in out
    for text in ("16 questions", "prose", "lexical", "hybrid vs bm25", "prose - lexical"):
        assert text in out
    assert "nan" not in out and "None" not in out


def test_small_p_is_not_printed_as_zero(capsys):
    out = printed(capsys, two_ways([1] * 40, [0.5] * 40))
    assert "<0.001" in out and " 0.000 " not in out


def test_minus_zero_is_not_printed(capsys):
    out = printed(capsys, two_ways([0.5] * 8, [0.50001] * 8))
    assert "-0.000" not in out and "+0.000" in out


def test_says_when_a_group_is_too_small(capsys):
    out = printed(capsys, two_ways([1] * 8, [0] * 8) + two_ways([1], [0], kind="standalone", start=50))
    assert "standalone" in out and f"{MIN_TOPICS} topics" in out


def test_one_way_has_nothing_to_compare(capsys):
    out = printed(capsys, [row(str(i), BM25, 0.5) for i in range(6)])
    assert "0.500" in out and "nothing to compare" in out


def test_the_time_prints_without_p(capsys):
    out = printed(capsys, two_ways([1] * 6, [0] * 6), "ms")
    assert "10.0" in out and "p" not in out.split()


def test_too_few_topics_everywhere(capsys):
    out = printed(capsys, two_ways([1, 1], [0, 0]))
    assert "no averages" in out and f"{MIN_TOPICS} topics" in out and "nan" not in out
