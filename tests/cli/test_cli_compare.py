# alfa compare, failures and times: they read the csv of alfa eval, and say which way is better, where the answers were lost and what is slow
import pytest

from helpers.cli import cli, fails, loaded_after, run
from rag_fs.config import Config
from rag_fs.eval.rows import GROUPS, METRICS, load_rows
from rag_fs.eval.run import save_run


def row(i, mode, rerank, rr, kind):
    return {"qid": f"q{i:03}", "topic_id": f"t{i // 2:02}", "split": "dev", "evidence_type": kind, "language": "el" if i % 2 else "en",
            "key_term_loc": "content" if kind == "lexical" else None, "chunk_strategy": "content_aware", "mode": mode, "rerank": rerank,
            "quality": "clean" if i % 3 else "flagged", "file_type": ".pdf" if i % 4 else "mixed",
            "recall": 1, "hit_1": int(rr == 1), "hit_5": int(rr > 0), "rr": rr, "ndcg": rr, "pool_rank": 1, "final_rank": 1,
            "file_hit_1": int(rr == 1), "file_hit_5": int(rr > 0), "file_rr": rr,
            "ms_bm25": 1.0, "ms_embed_query": None, "ms_dense": None, "ms_fusion": None, "ms_rerank": None, "ms_total": 5.0}


@pytest.fixture
def results(tmp_path):
    rows = []
    for i in range(24):
        kind = "lexical" if i % 2 else "prose"
        rows += [row(i, "bm25", 0, 0.5, kind), row(i, "hybrid", 0, 1.0 if kind == "prose" else 0.5, kind)]
    return save_run(rows, Config(), tmp_path / "results", "try", [])


def test_the_usual_run(results, capsys):
    out, err = run(capsys, "compare", results)
    assert "24 questions" in out and "12 topics" in out and "hybrid vs bm25" in out
    assert "mrr" in out and "prose - lexical" in out and "+0.500" in out and err == ""


def test_the_file_does_not_change(results, capsys):
    before = {path: path.read_bytes() for path in results.parent.iterdir()}
    run(capsys, "compare", results)
    assert {path: path.read_bytes() for path in results.parent.iterdir()} == before


@pytest.mark.parametrize("metric", list(METRICS))
@pytest.mark.parametrize("by", list(GROUPS))
def test_every_metric_and_group(results, capsys, metric, by):
    out, _ = run(capsys, "compare", results, "--metric", metric, "--by", by)
    assert metric in out and "nan" not in out and "None" not in out


# the rows of grep, with empty places in the csv where the others have numbers
@pytest.fixture
def with_grep(results):
    rows = load_rows(results)
    empty = dict.fromkeys(["recall", "hit_1", "hit_5", "rr", "ndcg", "pool_rank", "final_rank", "ms_bm25", "ms_total"])
    rows += [r | empty | {"mode": "grep", "chunk_strategy": None, "file_rr": 0.25} for r in rows if r["mode"] == "bm25"]
    return save_run(rows, Config(), results.parent, "grep", [])


@pytest.mark.parametrize("metric", list(METRICS))
def test_grep_only_where_files_are_measured(with_grep, capsys, metric):
    out, _ = run(capsys, "compare", with_grep, "--metric", metric)
    assert ("hybrid vs grep" in out) == ("bm25 vs grep" in out) == metric.startswith("file-")
    assert "nan" not in out and "None" not in out


def test_grep_by_hand(with_grep, capsys):
    out, _ = run(capsys, "compare", with_grep, "--metric", "file-mrr")
    line = next(line for line in out.splitlines() if line.startswith("bm25 vs grep"))
    assert "+0.250 (+0.250 to +0.250)" in line


def test_by_language(results, capsys):
    out, _ = run(capsys, "compare", results, "--by", "language")
    assert "el - en" in out and "prose" not in out


@pytest.mark.parametrize("flag", [["--metric", "bleu"], ["--by", "author"]])
def test_unknown_choice(results, capsys, flag):
    assert "invalid choice" in fails(capsys, "compare", results, *flag)


def test_no_file(tmp_path, capsys):
    assert "nothing.csv" in fails(capsys, "compare", tmp_path / "nothing.csv")


# the yaml is next to the csv with the same name: easy to give the wrong one
def test_the_yaml_instead_of_the_csv(results, capsys):
    assert "alfa eval" in fails(capsys, "compare", results.with_suffix(".yaml"))


@pytest.mark.parametrize("data", [b"", b"qid,mode\n", b"a,b\n1,2\n", b"a,b\nx,y\n", b"qid,mode\nq001,bm25\n", b"qid\nq001,2,3\n",
                                  b"\xff\xfe\x00\x01", b"PK\x03\x04\x00\x00"])
def test_a_file_that_is_not_results(tmp_path, capsys, data):
    file = tmp_path / "other.csv"
    file.write_bytes(data)
    assert "alfa eval" in fails(capsys, "compare", file)


def test_only_the_header(results, capsys):
    results.write_text(results.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    assert "alfa eval" in fails(capsys, "compare", results)


def test_a_line_that_was_deleted(results, capsys):
    lines = results.read_text(encoding="utf-8").splitlines()
    results.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert "q023" in fails(capsys, "compare", results)


# ---------- --base: another run, for example with another chunker ----------

@pytest.fixture
def base(results, tmp_path):
    rows = load_rows(results)
    for r in rows:
        r["rr"] = 0.25 if r["mode"] == "bm25" else r["rr"]
    return save_run(rows, Config(), tmp_path / "results", "older", [])


def test_base(results, base, capsys):
    out, err = run(capsys, "compare", results, "--base", base)
    assert out.splitlines()[0] == "try.csv minus older.csv" and err == ""
    assert "24 questions, 12 topics" in out and "hybrid vs bm25" not in out
    better, same = [next(line for line in out.splitlines() if line.startswith(name)) for name in ("bm25 vs base bm25", "hybrid vs base hybrid")]
    assert "+0.250 (+0.250 to +0.250)" in better and "+0.000 (+0.000 to +0.000)" in same


def test_base_the_other_way_round(results, base, capsys):
    out, _ = run(capsys, "compare", base, "--base", results)
    assert "-0.250 (-0.250 to -0.250)" in out


def test_base_the_same_file(results, capsys):
    out, _ = run(capsys, "compare", results, "--base", results)
    assert "+0.000 (+0.000 to +0.000)" in out and "nan" not in out and "+0.250" not in out


@pytest.mark.parametrize("metric", list(METRICS))
@pytest.mark.parametrize("by", list(GROUPS))
def test_base_every_metric_and_group(results, base, capsys, metric, by):
    out, _ = run(capsys, "compare", results, "--base", base, "--metric", metric, "--by", by)
    assert "vs base" in out and "nan" not in out and "None" not in out


def test_base_no_file(results, tmp_path, capsys):
    assert "nothing.csv" in fails(capsys, "compare", results, "--base", tmp_path / "nothing.csv")


def test_base_is_not_results(results, capsys):
    assert "try.yaml is not a csv" in fails(capsys, "compare", results, "--base", results.with_suffix(".yaml"))


def test_base_with_other_questions(results, tmp_path, capsys):
    fewer = [r for r in load_rows(results) if r["qid"] != "q005"]
    other = save_run(fewer, Config(), tmp_path / "results", "fewer", [])
    assert "q005" in fails(capsys, "compare", results, "--base", other)


def test_loads_no_models(results):
    code = "from rag_fs.cli import main\nmain(['compare', sys.argv[1]])"
    assert loaded_after(["sentence_transformers", "torch", "pandas", "rag_fs.ingest.pipeline"], code, results) == "[]"


# scipy.stats is slow to load: the other commands should not wait for it
def test_the_statistics_load_only_here():
    assert loaded_after(["scipy.stats", "rag_fs.eval.compare"], "import rag_fs.cli") == "[]"


# ---------- alfa failures ----------

@pytest.fixture
def lost(tmp_path):
    rows = []
    for i in range(12):
        kind = "lexical" if i % 2 else "prose"
        rows += [row(i, "bm25", 0, 1.0, kind), row(i, "bm25", 1, 0.0 if i == 4 else 1.0, kind)]
    rows[2] |= {"rr": 0.0, "hit_5": 0, "recall": 0, "pool_rank": None}
    return save_run(rows, Config(), tmp_path / "results", "try", [])


def test_failures(lost, capsys):
    before = {path: path.read_bytes() for path in lost.parent.iterdir()}
    out, err = run(capsys, "failures", lost)
    lines = [line.split() for line in out.splitlines()]
    assert ["bm25", "1", "(8%)", "1", "0", "0"] in lines and ["bm25+rerank", "1", "(8%)", "0", "0", "1"] in lines
    assert "prose, 6 questions" in out and "lexical, 6 questions" in out and "q001" not in out and err == ""
    assert {path: path.read_bytes() for path in lost.parent.iterdir()} == before


def test_failures_list(lost, capsys):
    out, _ = run(capsys, "failures", lost, "--list")
    assert "bm25, not found: q001" in out and "bm25+rerank, lost by rerank: q004" in out


@pytest.mark.parametrize("by, groups", [("type", ["prose", "lexical"]), ("language", ["el", "en"]), ("key-term", ["content"]),
                                        ("quality", ["clean", "flagged"]), ("file-type", [".pdf", "mixed"])])
def test_failures_by(lost, capsys, by, groups):
    out, _ = run(capsys, "failures", lost, "--by", by)
    titles = [line.split(",")[0] for line in out.splitlines() if " questions " in line and "failed" in line]
    assert titles == ["all", *groups] and set(GROUPS) == {"type", "language", "key-term", "quality", "file-type"}


def test_failures_of_a_file_that_is_not_results(lost, tmp_path, capsys):
    assert "alfa eval" in fails(capsys, "failures", lost.with_suffix(".yaml"))
    assert "nothing.csv" in fails(capsys, "failures", tmp_path / "nothing.csv")
    assert "invalid choice" in fails(capsys, "failures", lost, "--by", "color")


# ---------- alfa times ----------

def test_times(results, capsys):
    before = {path: path.read_bytes() for path in results.parent.iterdir()}
    out, err = run(capsys, "times", results)
    lines = [line.split() for line in out.splitlines()]
    assert "24 questions" in out and err == ""
    for line in (["bm25", "bm25", "1.0", "1.0"], ["bm25", "total", "5.0", "5.0"], ["hybrid", "total", "5.0", "5.0"]):
        assert lines.count(line) == 1
    assert "rerank" not in out and "None" not in out       # it never ran, so its cells in the csv are empty
    assert {path: path.read_bytes() for path in results.parent.iterdir()} == before


def test_times_of_a_file_that_is_not_results(results, tmp_path, capsys):
    assert "alfa eval" in fails(capsys, "times", results.with_suffix(".yaml"))
    assert "nothing.csv" in fails(capsys, "times", tmp_path / "nothing.csv")
