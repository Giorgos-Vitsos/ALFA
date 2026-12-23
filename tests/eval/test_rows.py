"""One line of the results table: one question, searched in one way.

result_row(query, relevant, result, chunk_strategy) -> dict, column name -> value
    query      the question, as it is in queries.jsonl
    relevant   set with the chunk_id of the right chunks
    result     what Retriever.search gave back
    recall looks at the whole pool, everything else at the first 5 of final
"""
import csv
import inspect
import io
import re
from pathlib import Path

import pytest

from helpers.cases import cases
from rag_fs.eval.rows import result_row
from rag_fs.models import GoldSpan, Hit, Query, RetrievalResult
from rag_fs.retrieve import retriever

COLUMNS = ["qid", "topic_id", "split", "evidence_type", "language", "key_term_loc", "chunk_strategy", "mode", "rerank",
           "recall", "hit_1", "hit_5", "rr", "ndcg", "pool_rank", "final_rank",
           "ms_bm25", "ms_embed_query", "ms_dense", "ms_fusion", "ms_rerank", "ms_total"]


def query(**changes):
    values = dict(qid="q001", topic_id="t01", evidence_type="lexical", split="dev", text="what is a tlb?",
                  gold=[GoldSpan(Path("a.txt"), 0, 10, "x" * 10, "sha")], author="someone", language="en",
                  key_term="tlb", key_term_loc="content")
    return Query(**(values | changes))


def hits(ids):
    return [Hit(id, Path("a.txt"), 1.0) for id in ids]


def row(pool, relevant, final=None, mode="bm25", timings=None, **changes):
    """pool and final are strings, one letter per chunk. No final: the first 5 of the pool, as without reranker"""
    final = pool[:5] if final is None else final
    timings = {"bm25": 2.0, "total": 3.0} if timings is None else timings
    result = RetrievalResult("what is a tlb?", mode, hits(pool), hits(final), timings)
    return result_row(query(**changes), set(relevant), result, "content_aware")


# ---------- who the line is about ----------

def test_columns_and_their_order():
    assert list(row("abcde", "a")) == COLUMNS


def test_the_question_is_copied():
    line = row("abcde", "a", mode="hybrid")
    assert [line[name] for name in COLUMNS[:8]] == ["q001", "t01", "dev", "lexical", "en", "content", "content_aware", "hybrid"]


def test_no_key_term():
    assert row("abcde", "a", evidence_type="prose", key_term=None, key_term_loc=None)["key_term_loc"] is None


# ---------- the numbers, counted by hand ----------

NUMBERS = ("recall", "hit_1", "hit_5", "rr", "ndcg", "pool_rank", "final_rank")


@cases("pool, relevant, expected", {
    "first": ("abcdefg", "a", (1, 1, 1, 1, 1, 1, 1)),
    "third": ("abcdefg", "c", (1, 0, 1, 1 / 3, 0.5, 3, 3)),
    "fifth": ("abcdefg", "e", (1, 0, 1, 1 / 5, 0.38685, 5, 5)),
    "sixth, only in the pool": ("abcdefg", "f", (1, 0, 0, 0, 0, 6, None)),
    "nowhere": ("abcdefg", "z", (0, 0, 0, 0, 0, None, None)),
    "two right, first and third": ("abcdefg", "ac", (1, 1, 1, 1, 0.91972, 1, 1)),
    "two right, one never found": ("abcdefg", "bz", (1, 0, 1, 1 / 2, 0.38685, 2, 2)),
    "nothing found": ("", "a", (0, 0, 0, 0, 0, None, None)),
    "less than five found": ("ab", "b", (1, 0, 1, 1 / 2, 0.63093, 2, 2)),
})
def test_numbers(pool, relevant, expected):
    line = row(pool, relevant)
    assert tuple(line[name] for name in NUMBERS) == pytest.approx(expected, abs=1e-5)


def test_right_at_the_end_of_a_pool_of_30():
    pool = [f"c{i}" for i in range(1, 31)]
    line = row(pool, {"c30"})
    assert (line["recall"], line["pool_rank"], line["final_rank"]) == (1, 30, None)


def test_the_reranker_lifts_the_right_chunk():
    line = row("abcdefgh", "h", final="habcd")
    assert (line["pool_rank"], line["final_rank"], line["hit_1"], line["rr"]) == (8, 1, 1, 1)


def test_the_reranker_loses_the_right_chunk():
    line = row("abcdefgh", "a", final="bcdef")
    assert (line["recall"], line["hit_5"], line["rr"], line["ndcg"]) == (1, 0, 0, 0)
    assert (line["pool_rank"], line["final_rank"]) == (1, None)


# top_k is a setting that will be tuned, the numbers must still mean the same
def test_top_k_of_10_still_counts_the_first_5():
    line = row("abcdefghij", "g", final="abcdefghij")
    assert (line["hit_5"], line["rr"], line["ndcg"]) == (0, 0, 0)
    assert line["final_rank"] == 7


def test_yes_and_no_are_written_as_1_and_0():
    line = row("abcde", "b")
    assert [str(line[name]) for name in ("rerank", "recall", "hit_1", "hit_5")] == ["0", "1", "0", "1"]


# ---------- time ----------

def test_parts_that_did_not_run_are_empty_not_zero():
    line = row("abcde", "a", timings={"bm25": 2.0, "total": 3.0})
    assert [line[name] for name in COLUMNS[-6:]] == [2.0, None, None, None, None, 3.0]


def test_every_part_has_its_own_column():
    timings = {"bm25": 1.0, "embed_query": 2.0, "dense": 3.0, "fusion": 4.0, "rerank": 5.0, "total": 16.0}
    line = row("abcde", "a", mode="hybrid", timings=timings)
    assert [line[name] for name in COLUMNS[-6:]] == [1.0, 2.0, 3.0, 4.0, 5.0, 16.0]


@cases("timings, expected", {
    "ran": ({"bm25": 1.0, "rerank": 5.0, "total": 6.0}, 1),
    "ran in no time": ({"bm25": 1.0, "rerank": 0.0, "total": 1.0}, 1),
    "did not run": ({"bm25": 1.0, "total": 1.0}, 0),
})
def test_rerank_is_what_really_ran(timings, expected):
    assert row("abcde", "a", timings=timings)["rerank"] == expected


# ---------- mistakes and use ----------

def test_no_right_chunk_is_a_data_problem_and_names_the_question():
    with pytest.raises(ValueError, match="q042"):
        row("abcde", "", qid="q042")


def test_nothing_is_changed():
    asked, right = query(), {"b"}
    result = RetrievalResult("what is a tlb?", "bm25", hits("abcdefg"), hits("abcde"), {"bm25": 2.0, "total": 3.0})
    result_row(asked, right, result, "content_aware")
    assert asked == query() and right == {"b"}
    assert [hit.chunk_id for hit in result.pool] == list("abcdefg") and result.timings == {"bm25": 2.0, "total": 3.0}


def test_lines_of_all_modes_fit_in_one_csv():
    lines = [row("abcde", "b"), row("abcde", "z", mode="dense", timings={"embed_query": 1.0, "dense": 1.0, "total": 2.0})]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(lines[0]))
    writer.writeheader()
    writer.writerows(lines)
    back = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert [line["mode"] for line in back] == ["bm25", "dense"]
    assert [line["final_rank"] for line in back] == ["2", ""]
    assert [line["ms_bm25"] for line in back] == ["2.0", ""]


def test_every_timing_of_the_retriever_has_a_column():
    written = set(re.findall(r'timings\["(\w+)"\]', inspect.getsource(retriever)))
    assert written == {name.removeprefix("ms_") for name in COLUMNS if name.startswith("ms_")}
