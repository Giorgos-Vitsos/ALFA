"""One line of the results table: one question, searched in one way.

result_row(query, relevant, result, chunk_strategy) -> dict, column name -> value
    query      the question, as it is in queries.jsonl
    relevant   set with the chunk_id of the right chunks
    result     what Retriever.search gave back
    recall looks at the whole pool, everything else at the first 5 of final

lost_at(row) -> one of LOST, or None when the right chunk is in the first 5
    not found        it is not in the pool at all
    lost by rerank   it was in the first 5 of the pool, and the reranker took it out
    found low        it is in the pool, but it was never in the first 5
file_hit_1, file_hit_5, file_rr: the same numbers for files, a file counts at the place of its first chunk
    (only the files of the first 5 chunks, so another top_k does not change them)
file_row(query, files, mode) -> the same columns for a search that finds files and has no chunks, like grep
FILE_COLUMNS: what alfa eval adds about the files of the answer (answer_files in run.py)
"""
import csv
import inspect
import io
import re
from pathlib import Path

import pytest

from helpers.cases import cases
from rag_fs.config import Config
from rag_fs.eval.compare import TESTS
from rag_fs.eval.rows import CHUNK_COLUMNS, FILE_COLUMNS, file_row, GROUPS, K, load_rows, LOST, lost_at, METRICS, QUERY_COLUMNS, result_row, TEXT_COLUMNS
from rag_fs.eval.run import save_run
from rag_fs.eval.stats import mcnemar, wilcoxon_test
from rag_fs.models import GoldSpan, Hit, Query, RetrievalResult
from rag_fs.retrieve import retriever


COLUMNS = ["qid", "topic_id", "split", "evidence_type", "language", "key_term_loc", "chunk_strategy", "mode", "rerank",
           "recall", "hit_1", "hit_5", "rr", "ndcg", "pool_rank", "final_rank",
           "file_hit_1", "file_hit_5", "file_rr", "ms_bm25", "ms_embed_query", "ms_dense", "ms_fusion", "ms_rerank", "ms_total"]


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


# load_rows keeps as text exactly the columns that are text, every other one is a number
def test_the_text_columns():
    line = row("abcde", "a", timings={name: 1.0 for name in ("bm25", "total")})
    texts = {name for name, value in line.items() if isinstance(value, str)}
    assert set(TEXT_COLUMNS) == texts | set(FILE_COLUMNS) and set(QUERY_COLUMNS) < set(TEXT_COLUMNS)
    assert FILE_COLUMNS == ("quality", "file_type")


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


# ---------- the same for files ----------

# one letter per chunk, the letter is its file
def files(found, *right, final=None):
    pool = [Hit(f"{path}#{i}", Path(path), 1.0) for i, path in enumerate(found)]
    result = RetrievalResult("?", "bm25", pool, pool[:5] if final is None else [pool[i] for i in final], {"total": 1.0})
    asked = query(gold=[GoldSpan(Path(path), 0, 10, "x" * 10, "sha") for path in right])
    line = result_row(asked, {"none of them"}, result, "naive")
    return line["file_hit_1"], line["file_hit_5"], line["file_rr"]


@cases("found, right, expected", {
    "first": ("abc", "a", (1, 1, 1)),
    "two chunks of one file are one place": ("aab", "b", (0, 1, 1 / 2)),
    "the file comes back later": ("aba", "b", (0, 1, 1 / 2)),
    "its second chunk does not count": ("abbb", "b", (0, 1, 1 / 2)),
    "fifth": ("abcde", "e", (0, 1, 1 / 5)),
    "not there": ("abcde", "z", (0, 0, 0)),
    "nothing found": ("", "a", (0, 0, 0)),
    "two copies, the first that is found": ("xba", "ab", (0, 1, 1 / 2)),
})
def test_the_place_of_the_right_file(found, right, expected):
    assert files(found, *right) == pytest.approx(expected)


# the file is right and the chunk is not: the person opens the right file
def test_the_right_file_with_the_wrong_chunk():
    line = row("abcde", "z")
    assert (line["hit_5"], line["file_hit_5"], line["file_rr"]) == (0, 1, 1)


# top_k 10: b is the second file, but its chunk is the sixth
def test_the_files_of_the_first_5_chunks():
    assert files("aaaaab", "b", final=range(6)) == (0, 0, 0)


def test_the_files_come_from_the_order_of_the_reranker():
    assert files("abcdefg", "g", final=[6, 0, 1, 2, 3]) == (1, 1, 1)
    assert files("abcdefg", "a", final=[1, 2, 3, 4, 5]) == (0, 0, 0)


def test_a_search_that_finds_files():
    line = file_row(query(), [Path("b.txt"), Path("a.txt")], "grep")
    assert list(line) == COLUMNS
    assert [line[name] for name in COLUMNS[:6]] == ["q001", "t01", "dev", "lexical", "en", "content"]
    assert (line["mode"], line["rerank"], line["file_hit_1"], line["file_hit_5"], line["file_rr"]) == ("grep", 0, 0, 1, 0.5)
    assert {line[name] for name in COLUMNS if name in CHUNK_COLUMNS or name.startswith("ms_")} == {None}   # not zero


@cases("place, expected", {"fifth": (5, (0, 1, 1 / 5)), "sixth": (6, (0, 0, 0))})
def test_only_the_first_5_files_count(place, expected):
    found = [Path(f"{i}.txt") for i in range(1, 9)]
    found[place - 1] = Path("a.txt")
    line = file_row(query(), found, "grep")
    assert (line["file_hit_1"], line["file_hit_5"], line["file_rr"]) == pytest.approx(expected)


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


# ---------- where the answer was lost ----------

BEFORE, AFTER = {"bm25": 1.0, "total": 1.0}, {"bm25": 1.0, "rerank": 5.0, "total": 6.0}


@cases("pool, relevant, final, expected", {
    "first": ("abcdefg", "a", None, None),
    "fifth": ("abcdefg", "e", None, None),
    "sixth": ("abcdefg", "f", None, "found low"),
    "not in the pool": ("abcdefg", "z", None, "not found"),
    "the search found nothing": ("", "z", None, "not found"),
    "the reranker lifts it": ("abcdefgh", "h", "habcd", None),
    "the reranker leaves it fifth": ("abcdefgh", "a", "bcdea", None),
    "the reranker takes out the first": ("abcdefgh", "a", "bcdef", "lost by rerank"),
    "the reranker takes out the fifth": ("abcdefgh", "e", "abcdf", "lost by rerank"),
    "sixth, and the reranker does not lift it": ("abcdefgh", "f", "abcde", "found low"),
    "not in the pool, with the reranker": ("abcdefgh", "z", "hgfed", "not found"),
    "two right, the reranker takes out one": ("abcdefgh", "ab", "bcdef", None),
    "two right, only the best counts": ("abcdefgh", "ch", "abdef", "lost by rerank"),
})
def test_lost_at(pool, relevant, final, expected):
    assert lost_at(row(pool, relevant, final=final, timings=AFTER if final else BEFORE)) == expected


# with a top_k of 10 a chunk in place 7 has a final_rank, but it is still out of the first 5
def test_lost_at_with_top_k_of_10():
    assert lost_at(row("abcdefghij", "g", final="abcdefghij", timings=BEFORE)) == "found low"
    assert lost_at(row("abcdefghij", "a", final="bcdefgahij", timings=AFTER)) == "lost by rerank"


def test_lost_has_every_place():
    assert LOST == ("not found", "found low", "lost by rerank")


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


# ---------- the metrics and the groups of alfa compare ----------

def test_the_metrics_look_at_columns_of_the_csv():
    assert {column for column, _, _ in METRICS.values()} <= set(COLUMNS) and set(GROUPS.values()) <= set(COLUMNS) | set(FILE_COLUMNS)
    assert f"hit@{K}" in METRICS


# yes/no metrics with mcnemar, decimals with wilcoxon, no test for the time (plan, step 13)
def test_every_metric_has_the_right_test():
    tests = {name: test and TESTS[test] for name, (_, test, _) in METRICS.items()}
    assert tests == {"recall": mcnemar, "hit@1": mcnemar, "hit@5": mcnemar, "mrr": wilcoxon_test,
                     "mrr-found": wilcoxon_test, "ndcg": wilcoxon_test, "ms": None,
                     "file-hit@1": mcnemar, "file-hit@5": mcnemar, "file-mrr": wilcoxon_test}


# ---------- load_rows ----------

@pytest.fixture
def saved(tmp_path):
    def one(ids, timings):
        hits = [Hit(id, Path("a"), 1.0) for id in ids]
        return result_row(query(key_term_loc=None), {"b"}, RetrievalResult("?", "bm25", hits, hits, timings), "naive")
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
    assert (first["mode"], first["rerank"]) == ("bm25", 0) and first["qid"] == "q001"


# an empty place in the csv is None and a number is 6.0, and it still says the same
def test_lost_at_after_the_csv(tmp_path):
    lines = [row("abcdefg", "f") | {"quality": "clean", "file_type": ".pdf"}, row("abcdefg", "z") | {"quality": "flagged", "file_type": "mixed"},
             row("abcdefg", "a") | {"quality": "clean", "file_type": ".7z"}]
    loaded = load_rows(save_run(lines, Config(), tmp_path, "try", []))
    assert [lost_at(line) for line in loaded] == ["found low", "not found", None]
    assert [(line["quality"], line["file_type"]) for line in loaded] == [("clean", ".pdf"), ("flagged", "mixed"), ("clean", ".7z")]
