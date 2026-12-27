"""The tables that compare the ways to search, from the rows of alfa eval.

A way is (mode, rerank). parts is a dict: name of a group of questions -> its rows.

ways(rows, metric) -> list of ways            recall only without the reranker: the pool is the same with it
pairs(rows, metric) -> list of (a, b)         the comparisons that the rows can answer
split_by(rows, column) -> parts               types in the order of label, the rest by name, rows with no value left out
means(parts, metric) -> list of dict          way, group, questions, mean, low, high
compare(parts, metric) -> list of dict        group, a, b, questions, higher, lower, mean, low, high, p, p_holm
between(parts, metric) -> list of dict        first, second, what, mean, low, high: is the number bigger in the first group?
Fewer than MIN_TOPICS topics: no line at all.

Two runs (two csv), for example with another chunker:
join_runs(rows, base) -> rows                 the rows of both, the mode of the base ones starts with "base "
pair_to_base(rows, metric) -> list of (a, b)  like pairs, but each way with itself in the base: (hybrid, base hybrid)
compare and between take pair_to_base in the place of pairs: compare(parts, metric, pair_to_base)

failures(parts) -> list of dict               group, way, questions, lost: {each place of LOST: list of qid}

times(rows) -> list of dict                   way, stage, questions, median, p95: one line for each stage of each way
    the ways as they are in the rows, the stages as they are in STAGES, a stage that never ran has no line
    p95 is a time that was really measured: at least 95% of the searches were that fast or faster
"""
import random
from statistics import mean

import pytest

from helpers.evals import ALL, BM25, BM25_R, DENSE, DENSE_R, GREP, grep_row, HYBRID, HYBRID_R, row, timed, two_ways
from rag_fs.eval.compare import between, compare, failures, join_runs, means, MIN_TOPICS, pair_to_base, pairs, SEED, split_by, times, ways
from rag_fs.eval.rows import LOST
from rag_fs.eval.stats import bootstrap, holm, interaction, wilcoxon_test
from rag_fs.models import UserError


# ---------- which ways and which comparisons ----------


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


# grep has no chunks, so it is only in the metrics of files; it is what everything else is compared to
def test_grep_is_only_in_the_metrics_of_files():
    rows = [row("1", way) for way in ALL] + [grep_row("1")]
    for metric in ("recall", "hit@1", "hit@5", "mrr", "mrr-found", "ndcg", "ms"):
        assert GREP not in ways(rows, metric) and pairs(rows, metric) == pairs(rows[:-1], metric)
    for metric in ("file-hit@1", "file-hit@5", "file-mrr"):
        assert ways(rows, metric) == [*ALL, GREP]
        found = pairs(rows, metric)
        assert found[:9] == pairs(rows[:-1], "mrr") and set(found[9:]) == {(way, GREP) for way in ALL} and len(found) == 15


def test_recall_with_grep_when_everything_ran_with_the_reranker():
    assert ways([row("1", BM25_R), grep_row("1")], "recall") == [BM25_R]


def test_compare_with_grep_by_hand():
    rows = [row(str(i), BM25, 0.0, file_rr=1.0) for i in range(6)] + [grep_row(str(i), 0.25) for i in range(6)]
    line, = compare({"all": rows}, "file-mrr")
    assert (line["a"], line["b"], line["higher"], line["mean"]) == (BM25, GREP, 6, 0.75)
    assert [(m["way"], m["mean"]) for m in means({"all": rows}, "file-mrr")] == [(BM25, 1), (GREP, 0.25)]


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


# ---------- two runs: what changed, each way with itself ----------

def base(way):
    return "base " + way[0], way[1]


def one_run(way, numbers, kind="prose", start=0, **more):
    return [row(f"{i:03}", way, rr, kind=kind, **more) for i, rr in enumerate(numbers, start=start)]


def test_join_marks_the_rows_of_the_base():
    new, old = one_run(BM25, [1, 0.5]), one_run(BM25, [0.2, 0])
    assert join_runs(new, old) == new + [{**r, "mode": "base bm25"} for r in old]
    assert {r["mode"] for r in new + old} == {"bm25"}  # what we gave did not change


# a way that only one run has cannot be compared
def test_join_keeps_only_the_ways_of_both():
    new = [row("1", way) for way in (BM25, DENSE, HYBRID_R)]
    old = [row("1", way) for way in (HYBRID, HYBRID_R, BM25)]
    assert [(r["mode"], r["rerank"]) for r in join_runs(new, old)] == [BM25, HYBRID_R, base(HYBRID_R), base(BM25)]


def test_join_with_no_common_way():
    with pytest.raises(UserError, match="way"):
        join_runs(one_run(BM25, [1]), one_run(BM25_R, [1]))


# dev against test, or a question written between the two runs: the message says which
@pytest.mark.parametrize("new, old", [([1, 1, 1], [1, 1]), ([1, 1], [1, 1, 1])], ids=["only in the new", "only in the base"])
def test_join_with_other_questions(new, old):
    with pytest.raises(UserError, match="002") as error:
        join_runs(one_run(BM25, new), one_run(BM25, old))
    assert "000" not in str(error.value)


def test_pair_to_base_of_a_full_run():
    rows = join_runs([row("1", way) for way in ALL], [row("1", way) for way in ALL])
    assert pair_to_base(rows, "mrr") == [(way, base(way)) for way in ALL]
    assert pair_to_base(rows, "recall") == [(way, base(way)) for way in (BM25, DENSE, HYBRID)]


# recall is the same with the reranker, so when the other run has only that, it is what we compare
def test_pair_to_base_recall_when_one_run_has_only_the_reranker():
    rows = join_runs([row("1", way) for way in (BM25, BM25_R)], [row("1", BM25_R)])
    assert pair_to_base(rows, "recall") == [(BM25_R, base(BM25_R))]


# grep does not depend on the settings: its zero would only make holm stricter
def test_grep_is_not_compared_with_its_base():
    rows = join_runs([row("1", BM25), grep_row("1")], [row("1", BM25), grep_row("1")])
    assert pair_to_base(rows, "file-mrr") == [(BM25, base(BM25))]


def test_compare_two_runs_by_hand():
    rows = join_runs(one_run(HYBRID, [1, 1, 1, 0.5, 0, 0]), one_run(HYBRID, [0.5, 0, 0, 1, 0, 0]))
    line, = compare({"all": rows}, "mrr", pair_to_base)
    assert (line["a"], line["b"]) == (HYBRID, base(HYBRID))
    assert (line["questions"], line["higher"], line["lower"]) == (6, 3, 1)
    assert line["mean"] == pytest.approx(2 / 6) and line["low"] <= line["mean"] <= line["high"]  # the new minus the base
    assert line["p"] == line["p_holm"] == pytest.approx(wilcoxon_test([0.5, 1, 1, -0.5, 0, 0]))


def test_two_runs_with_the_questions_in_another_order():
    new, old = one_run(BM25, [1, 0.5, 0, 1, 0.2, 0]), one_run(BM25, [0, 0.5, 1, 0, 0, 0.2])
    same, other = compare({"all": join_runs(new, old)}, "mrr", pair_to_base), compare({"all": join_runs(new, old[::-1])}, "mrr", pair_to_base)
    assert same == other


# six ways are six comparisons, and holm counts all of them
def test_two_runs_holm():
    rng = random.Random(4)
    new = [row(str(i), way, rng.choice([0.5, 1])) for i in range(12) for way in ALL]
    old = [row(str(i), way, rng.choice([0, 0.2, 0.5])) for i in range(12) for way in ALL]
    lines = compare({"all": join_runs(new, old)}, "mrr", pair_to_base)
    assert [line["a"] for line in lines] == ALL
    assert [line["p_holm"] for line in lines] == pytest.approx(holm([line["p"] for line in lines]))
    assert any(line["p_holm"] > line["p"] for line in lines)


# did the change help the one type more than the other?
def test_two_runs_between_the_groups():
    new = one_run(BM25, [1] * 5) + one_run(BM25, [0.75] * 5, "lexical", 10)
    old = one_run(BM25, [0.25] * 5) + one_run(BM25, [0.5] * 5, "lexical", 10)
    lines = between(split_by(join_runs(new, old), "evidence_type"), "mrr", pair_to_base)
    found = {line["what"]: line["mean"] for line in lines}
    assert found == pytest.approx({"bm25": 0.25, "base bm25": -0.25, "bm25 vs base bm25": 0.5})


# ---------- the same rows give the same tables, and the averages agree with eval ----------

def test_same_tables_every_time():
    rng = random.Random(1)
    rows = [row(str(i), way, rng.random(), f"t{i // 3:02}", ("prose", "lexical", "structured")[i % 3]) for i in range(45) for way in ALL]
    parts = {"all": rows}
    assert compare(parts, "mrr") == compare(parts, "mrr") and means(parts, "mrr") == means(parts, "mrr")
    for line in means(parts, "mrr"):
        assert line["mean"] == pytest.approx(mean(r["rr"] for r in rows if (r["mode"], r["rerank"]) == line["way"]))


# ---------- failures ----------

def lost(qid, way, pool_rank, **more):
    return row(qid, way, 0.0, recall=int(pool_rank is not None), pool_rank=pool_rank, **more)


def test_failures_by_hand():
    rows = [row("1", BM25, 1.0), lost("2", BM25, None), lost("3", BM25, 9.0), lost("4", BM25, None),
            row("1", BM25_R, 0.5), lost("2", BM25_R, None), lost("3", BM25_R, 9.0), lost("4", BM25_R, 2.0)]
    assert failures({"all": rows}) == [
        {"group": "all", "way": BM25, "questions": 4, "lost": {"not found": ["2", "4"], "found low": ["3"], "lost by rerank": []}},
        {"group": "all", "way": BM25_R, "questions": 4, "lost": {"not found": ["2"], "found low": ["3"], "lost by rerank": ["4"]}}]


# these are counts and not averages: a small group is shown too
def test_failures_of_every_group():
    rows = [lost("1", BM25, None, quality="flagged"), row("2", BM25, 1.0), row("3", BM25, 1.0), lost("3", DENSE, 7.0)]
    lines = failures({"all": rows} | split_by(rows, "quality"))
    assert [(line["group"], line["way"], line["questions"], sum(map(len, line["lost"].values()))) for line in lines] == [
        ("all", BM25, 3, 1), ("all", DENSE, 1, 1), ("clean", BM25, 2, 0), ("clean", DENSE, 1, 1), ("flagged", BM25, 1, 1)]


def test_grep_is_not_in_the_failures():
    assert [line["way"] for line in failures({"all": [row("1", BM25), grep_row("1")]})] == [BM25]


def test_no_failures():
    line, = failures({"all": [row("1", HYBRID, 1.0)]})
    assert line["lost"] == {place: [] for place in LOST}


# ---------- times ----------

def test_times_by_hand():
    rows = [timed("1", BM25, bm25=2.0, total=3.0), timed("1", HYBRID_R, bm25=2.0, embed_query=9.0, dense=1.0, fusion=0.5, rerank=80.0, total=95.0),
            timed("2", BM25, bm25=6.0, total=9.0), timed("2", HYBRID_R, bm25=4.0, embed_query=7.0, dense=3.0, fusion=0.5, rerank=60.0, total=75.0),
            timed("3", BM25, bm25=1.0, total=2.0)]
    assert times(rows) == [
        {"way": BM25, "stage": "bm25", "questions": 3, "median": 2.0, "p95": 6.0},
        {"way": BM25, "stage": "total", "questions": 3, "median": 3.0, "p95": 9.0},
        {"way": HYBRID_R, "stage": "bm25", "questions": 2, "median": 3.0, "p95": 4.0},
        {"way": HYBRID_R, "stage": "embed_query", "questions": 2, "median": 8.0, "p95": 9.0},
        {"way": HYBRID_R, "stage": "dense", "questions": 2, "median": 2.0, "p95": 3.0},
        {"way": HYBRID_R, "stage": "fusion", "questions": 2, "median": 0.5, "p95": 0.5},
        {"way": HYBRID_R, "stage": "rerank", "questions": 2, "median": 70.0, "p95": 80.0},
        {"way": HYBRID_R, "stage": "total", "questions": 2, "median": 85.0, "p95": 95.0}]


# the times are 1, 2, 3... ms, so p95 is also how many searches were that fast
@pytest.mark.parametrize("count, p95", [(1, 1), (2, 2), (10, 10), (19, 19), (20, 19), (21, 20), (40, 38), (60, 57), (97, 93), (100, 95), (1000, 950)])
def test_p95(count, p95):
    numbers = list(range(1, count + 1))
    random.Random(1).shuffle(numbers)
    line, = times([timed(str(n), BM25, total=float(n)) for n in numbers])
    assert (line["questions"], line["median"], line["p95"]) == (count, (count + 1) / 2, p95)


def test_one_slow_search_does_not_move_the_median():
    line, = times([timed(str(i), DENSE, total=9000.0 if i == 7 else 10.0) for i in range(10)])
    assert (line["median"], line["p95"]) == (10.0, 9000.0)


# zero is a time, empty is not
def test_only_what_was_measured_counts():
    rows = [timed("1", BM25, bm25=0.0, total=4.0), timed("2", BM25, total=2.0), timed("3", BM25, bm25=0.0, total=6.0)]
    assert [(line["stage"], line["questions"], line["median"]) for line in times(rows)] == [("bm25", 2, 0.0), ("total", 3, 4.0)]


def test_grep_has_no_times():
    assert times([grep_row("1") | timed("1", GREP)]) == []
    assert {line["way"] for line in times([timed("1", BM25, total=1.0), timed("1", GREP)])} == {BM25}


def test_times_do_not_change_the_rows():
    rows = [timed(str(n), BM25, total=float(n)) for n in (3, 1, 2)]
    times(rows)
    assert [r["ms_total"] for r in rows] == [3.0, 1.0, 2.0]
