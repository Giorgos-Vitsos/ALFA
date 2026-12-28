# the tables that alfa eval, report and tune print
import re

from helpers.evals import BM25, GREP, grep_row, HYBRID_R, row, timed, two_ways
from rag_fs.eval.compare import join_runs, MIN_TOPICS, pair_to_base
from rag_fs.eval.report import print_comparison, print_failures, print_summary, print_times, print_tuning
from rag_fs.eval.rows import LOST


# ---------- alfa eval ----------

def test_the_table_of_every_type(capsys):
    rows = [row("1", BM25, 1.0), row("2", BM25, 0.0, recall=0), row("3", ("bm25", 1), 0.5, kind="lexical")]
    print_summary(rows, 30)
    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert [line for line in lines if "question" in line] == ["all, 3 questions", "prose, 2 questions", "lexical, 1 question"]
    assert lines[1].split("  ")[-1].strip() == "ms" and "recall@30" in lines[1] and "hit@5" in lines[1]
    assert lines[2].split() == ["bm25", "0.500", "0.500", "0.500", "0.500", "1.000", "0.500", "0.500", "0.500", "0.500", "10.0"]
    assert lines[3].split() == ["bm25", "+", "rerank", "1.000", "0.000", "1.000", "0.500", "0.500", "0.500", "0.000", "1.000", "0.500", "10.0"]


def test_nothing_in_the_pool_has_no_mrr_if_found(capsys):
    print_summary([row("1", BM25, 0.0, recall=0)], 30)
    assert capsys.readouterr().out.splitlines()[3].split() == ["bm25", "0.000", "0.000", "0.000", "0.000", "-", "0.000", "0.000", "0.000", "0.000", "10.0"]


# every number is under its name, and grep has only the numbers of files
def test_the_columns_of_the_table(capsys):
    print_summary([row("1", BM25, 0.0, file_rr=0.5, ms_total=12345.6), grep_row("1", 1.0)], 100)
    head, first, grep = capsys.readouterr().out.splitlines()[2:5]
    names = ["recall@100", "hit@1", "hit@5", "mrr@5", "mrr if found", "ndcg@5", "file hit@1", "file hit@5", "file mrr@5", "ms"]
    assert re.split(r"\s{2,}", head.strip()) == names
    ends = [head.index(name) + len(name) for name in names]
    assert [m.end() for m in re.finditer(r"\S+", first)][1:] == [m.end() for m in re.finditer(r"\S+", grep)][1:] == ends
    assert first.split()[-2:] == ["0.500", "12345.6"] and grep.split() == ["grep", *["-"] * 6, "1.000", "1.000", "1.000", "-"]


# the longest names there are, in alfa report --base
def test_the_columns_with_a_base(capsys):
    rows = [row("1", way, ms_total=1.0) for way in (BM25, ("base hybrid", 1))]
    print_summary(rows)
    head, *lines = capsys.readouterr().out.splitlines()[2:5]
    assert head.split()[0] == "recall" and len({len(line) for line in [head, *lines]}) == 1 and lines[1].startswith("base hybrid + rerank ")
    print_times([timed("1", way, total=1.0) for way in (BM25, ("base hybrid", 1))])
    lines = capsys.readouterr().out.splitlines()[2:5]
    assert len({len(line) for line in lines}) == 1 and lines[2].split() == ["base", "hybrid+rerank", "total", "1.0", "1.0"]


# ---------- the failures ----------

LOW = dict(rr=0.0, pool_rank=8.0)
NONE = dict(rr=0.0, recall=0)
FAILED = [row("q1", BM25, 1.0), row("q2", BM25, **NONE), row("q3", BM25, **LOW), row("q4", BM25, kind="lexical", **NONE),
          row("q1", HYBRID_R, 1.0), row("q2", HYBRID_R, 1.0), row("q3", HYBRID_R, 0.0), row("q4", HYBRID_R, 0.5, kind="lexical")]


def test_the_table_of_failures(capsys):
    print_failures(FAILED, "evidence_type")
    out = capsys.readouterr().out
    lines = [line.split() for line in out.splitlines() if line.startswith(("all,", "prose,", "lexical,", "bm25 ", "hybrid+rerank "))]
    assert lines == [
        ["all,", "4", "questions", "failed", "not", "found", "found", "low", "lost", "by", "rerank"],
        ["bm25", "3", "(75%)", "2", "1", "0"], ["hybrid+rerank", "1", "(25%)", "0", "0", "1"],
        ["prose,", "3", "questions", "failed", "not", "found", "found", "low", "lost", "by", "rerank"],
        ["bm25", "2", "(67%)", "1", "1", "0"], ["hybrid+rerank", "1", "(33%)", "0", "0", "1"],
        ["lexical,", "1", "question", "failed", "not", "found", "found", "low", "lost", "by", "rerank"],
        ["bm25", "1", "(100%)", "1", "0", "0"], ["hybrid+rerank", "0", "(0%)", "0", "0", "0"]]
    assert "q2" not in out


# to open them one by one: which questions, only where there are some
def test_the_names_of_the_failures(capsys):
    print_failures(FAILED, "evidence_type", True)
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    named = [line for line in lines if any(f", {place}:" in line for place in LOST)]
    assert named == ["bm25, not found: q2, q4", "bm25, found low: q3", "hybrid+rerank, lost by rerank: q3",
                     "bm25, not found: q2", "bm25, found low: q3", "hybrid+rerank, lost by rerank: q3",
                     "bm25, not found: q4"]


# ---------- the times ----------

def test_the_table_of_times(capsys):
    print_times([timed("q1", BM25, bm25=1.26, total=2.0), timed("q1", HYBRID_R, bm25=2.0, rerank=1234.5, total=1300.0), timed("q1", GREP),
                 timed("q2", BM25, bm25=3.0, total=4.0), timed("q2", HYBRID_R, bm25=2.0, rerank=1000.5, total=1100.0), timed("q2", GREP)])
    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert "2 questions" in lines[0] and "ms" in lines[0]
    assert [line.split() for line in lines[1:7]] == [
        ["way", "stage", "median", "p95"], ["bm25", "bm25", "2.1", "3.0"], ["bm25", "total", "3.0", "4.0"],
        ["hybrid+rerank", "bm25", "2.0", "2.0"], ["hybrid+rerank", "rerank", "1117.5", "1234.5"], ["hybrid+rerank", "total", "1200.0", "1300.0"]]
    assert len({len(line) for line in lines[1:7]}) == 1     # the numbers end under their names
    assert len(lines) == 8 and lines[7].startswith("p95") and "95%" in lines[7]


def test_the_times_of_one_question(capsys):
    print_times([timed("q1", BM25, total=2.0)])
    assert "1 question," in capsys.readouterr().out


# ---------- the comparisons ----------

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


# two runs: the same tables, but each way against itself in the base; a question of both runs counts once
def test_two_runs(capsys):
    new = [row(str(i), way, 1.0, kind=kind) for i, kind in enumerate(["prose"] * 6 + ["lexical"] * 6) for way in (BM25, HYBRID_R)]
    old = [r | {"rr": 0.25 if r["evidence_type"] == "prose" else 0.75} for r in new]
    print_comparison(join_runs(new, old), "mrr", "evidence_type", pair_to_base)
    out = capsys.readouterr().out
    assert "12 questions, 12 topics" in out and "nothing to compare" not in out
    for text in ("bm25 vs base bm25", "hybrid+rerank vs base hybrid+rerank", "prose - lexical: bm25 vs base bm25"):
        assert text in out
    assert "hybrid+rerank vs bm25" not in out
    assert out.count("+0.750 (") == 2 and out.count("+0.500 (") >= 3


# ---------- alfa tune ----------

def tuned(qid, topic, rr, setting="yaml", mode="bm25", rerank=0, chars=100):
    return {"setting": setting, "chunk_chars": chars, "qid": qid, "topic_id": topic, "mode": mode, "rerank": rerank, "rr": rr}


def test_the_tuning_table(capsys):
    rows = [tuned(f"q{i}", f"t{i}", 0.5, mode=mode, rerank=r) for i in range(6) for mode, r in (("bm25", 0), ("dense", 1))]
    rows += [tuned(f"q{i}", f"t{i}", 0.75 if r else 0.5, "rrf_k=10", mode, r, 88) for i in range(6) for mode, r in (("bm25", 0), ("dense", 1))]
    print_tuning(rows)
    lines = capsys.readouterr().out.splitlines()
    assert "dev, 6 questions" in lines[0]
    assert re.split(r"\s{2,}", lines[1].strip()) == ["setting", "chars", "bm25", "dense+rerank", "average", "minus the yaml"]
    assert lines[2].split() == ["yaml", "100", "0.500", "0.500", "0.500", "-"]
    assert lines[3].split() == ["rrf_k=10", "88", "0.500", "0.750", "0.625", "+0.125", "(+0.125", "to", "+0.125)"]


# with few topics the averages are there, only the range is missing
def test_the_tuning_table_with_few_topics(capsys):
    print_tuning([tuned("q1", "t1", 1.0), tuned("q1", "t1", 0.5, "rrf_k=10")])
    assert capsys.readouterr().out.splitlines()[3].split() == ["rrf_k=10", "100", "0.500", "0.500", "-"]
