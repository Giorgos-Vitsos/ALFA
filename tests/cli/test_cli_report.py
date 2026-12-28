# alfa report: reads the csv of alfa eval and writes a text next to it: which way is better, where the answers were lost, what is slow
# with --metric or --by it prints only that comparison and saves nothing
import pytest

from helpers.cli import fails, loaded_after, run
from rag_fs.config import Config
from rag_fs.eval.report import COMPARISONS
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


def folder(path):
    return {file.name: file.read_bytes() for file in path.parent.iterdir()}


def titles(text):
    return [line.strip("= ") for line in text.splitlines() if line.startswith("=====")]


# the part of the report under one title
def part(text, title):
    return text.split(f"===== {title} =====\n", 1)[1].split("\n\n\n=====", 1)[0].strip()


ALL_TITLES = ["averages", "mrr by type", "mrr by language", "recall by type", "hit@5 by quality", "file-mrr by type",
              "failures by type", "failures by quality", "times"]


def test_the_usual_run(results, capsys):
    before = folder(results)
    out, err = run(capsys, "report", results)
    text = results.with_suffix(".txt").read_text(encoding="utf-8")
    assert out == f"{text}\nreport in {results.with_suffix('.txt')}\n" and err == ""
    assert text.splitlines()[0] == "try.csv" and titles(text) == ALL_TITLES
    after = folder(results)
    assert set(after) - set(before) == {"try.txt"} and {name: after[name] for name in before} == before
    mrr = part(text, "mrr by type")
    assert "24 questions, 12 topics" in mrr and "hybrid vs bm25" in mrr and "prose - lexical" in mrr and "+0.500" in mrr
    assert "nan" not in text and "None" not in text


# the short look and the report must never say different numbers
@pytest.mark.parametrize("metric, by", COMPARISONS)
def test_a_part_is_the_same_as_the_short_look(results, capsys, metric, by):
    text = run(capsys, "report", results).out
    short = run(capsys, "report", results, "--metric", metric, "--by", by).out
    assert short.startswith(f"try.csv\n{part(text, f'{metric} by {by}')}\n")


def test_the_averages_of_the_report(results, capsys):
    lines = part(run(capsys, "report", results).out, "averages").splitlines()
    assert lines[0] == "all, 24 questions" and lines[1].split()[0] == "recall"
    assert [line.split()[4] for line in lines[2:4]] == ["0.500", "0.750"]


# it is made from the csv, so it can be made again after a change in the tables
def test_the_report_again(results, capsys):
    first = run(capsys, "report", results).out
    results.with_suffix(".txt").write_text("old report", encoding="utf-8")
    assert run(capsys, "report", results).out == first
    assert "old report" not in results.with_suffix(".txt").read_text(encoding="utf-8")


# what the run was: written by eval at the top of the yaml
def test_the_notes_of_the_run(results, capsys):
    path = save_run(load_rows(results), Config(), results.parent, "noted", ["device cuda:0", "sizes: chunks 3.0 MB, δοκιμή"])
    lines = run(capsys, "report", path).out.splitlines()
    assert lines[:5] == ["noted.csv", "", "noted.csv:", "    device cuda:0", "    sizes: chunks 3.0 MB, δοκιμή"]
    assert "chunk_size" not in "\n".join(lines) and "seed" not in "\n".join(lines)


def test_without_the_yaml(results, capsys):
    results.with_suffix(".yaml").unlink()
    assert titles(run(capsys, "report", results).out) == ALL_TITLES


# a csv with another ending must not be lost under its own report
def test_the_results_are_not_replaced(results, capsys):
    text = results.rename(results.with_suffix(".txt"))
    before = folder(text)
    assert "try.txt" in fails(capsys, "report", text) and folder(text) == before


def test_a_dot_in_the_name(results, capsys):
    path = save_run(load_rows(results), Config(), results.parent, "rrf0.5", [])
    run(capsys, "report", path)
    assert "rrf0.5.txt" in folder(path) and "rrf0.txt" not in folder(path)


@pytest.mark.parametrize("flags", [["--metric", "ndcg"], ["--by", "language"], ["--metric", "ms", "--by", "file-type"]])
def test_the_short_look_saves_nothing(results, capsys, flags):
    before = folder(results)
    out, _ = run(capsys, "report", results, *flags)
    assert folder(results) == before and titles(out) == [] and "report in" not in out
    assert ("failed: " in out) == ("--by" in flags)


def test_the_short_look_without_a_group_is_by_type(results, capsys):
    out, _ = run(capsys, "report", results, "--metric", "ndcg")
    assert out.splitlines()[1].startswith("ndcg, 24 questions") and "prose - lexical" in out


def test_the_short_look_without_a_metric_is_mrr(results, capsys):
    assert run(capsys, "report", results, "--by", "language").out.splitlines()[1].startswith("mrr, 24 questions")


@pytest.mark.parametrize("metric", list(METRICS))
@pytest.mark.parametrize("by", list(GROUPS))
def test_every_metric_and_group(results, capsys, metric, by):
    out, _ = run(capsys, "report", results, "--metric", metric, "--by", by)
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
    out, _ = run(capsys, "report", with_grep, "--metric", metric)
    assert ("hybrid vs grep" in out) == ("bm25 vs grep" in out) == metric.startswith("file-")
    assert "nan" not in out and "None" not in out


def test_grep_by_hand(with_grep, capsys):
    out, _ = run(capsys, "report", with_grep, "--metric", "file-mrr")
    line = next(line for line in out.splitlines() if line.startswith("bm25 vs grep"))
    assert "+0.250 (+0.250 to +0.250)" in line


def test_by_language(results, capsys):
    out, _ = run(capsys, "report", results, "--by", "language")
    assert "el - en" in out and "prose" not in out


@pytest.mark.parametrize("flag", [["--metric", "bleu"], ["--by", "author"]])
def test_unknown_choice(results, capsys, flag):
    assert "invalid choice" in fails(capsys, "report", results, *flag)


def test_no_file(tmp_path, capsys):
    assert "nothing.csv" in fails(capsys, "report", tmp_path / "nothing.csv")
    assert "nothing.csv" in fails(capsys, "report", tmp_path / "nothing.csv", "--metric", "mrr") and list(tmp_path.iterdir()) == []


def test_grep_in_the_report(with_grep, capsys):
    run(capsys, "report", with_grep)
    text = with_grep.with_suffix(".txt").read_text(encoding="utf-8")
    assert "bm25 vs grep" in part(text, "file-mrr by type") and "grep" not in part(text, "mrr by type")
    assert "grep" not in part(text, "failures by type") + part(text, "times") and "grep" in part(text, "averages")
    assert "nan" not in text and "None" not in text


# the yaml is next to the csv with the same name: easy to give the wrong one
def test_the_yaml_instead_of_the_csv(results, capsys):
    assert "alfa eval" in fails(capsys, "report", results.with_suffix(".yaml"))


@pytest.mark.parametrize("data", [b"", b"qid,mode\n", b"a,b\n1,2\n", b"a,b\nx,y\n", b"qid,mode\nq001,bm25\n", b"qid\nq001,2,3\n",
                                  b"\xff\xfe\x00\x01", b"PK\x03\x04\x00\x00"])
def test_a_file_that_is_not_results(tmp_path, capsys, data):
    file = tmp_path / "other.csv"
    file.write_bytes(data)
    assert "alfa eval" in fails(capsys, "report", file)


def test_only_the_header(results, capsys):
    results.write_text(results.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    assert "alfa eval" in fails(capsys, "report", results)


def test_a_line_that_was_deleted(results, capsys):
    lines = results.read_text(encoding="utf-8").splitlines()
    results.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert "q023" in fails(capsys, "report", results)


# ---------- --base: another run, for example with another chunker ----------

@pytest.fixture
def base(results, tmp_path):
    rows = load_rows(results)
    for r in rows:
        r["rr"] = 0.25 if r["mode"] == "bm25" else r["rr"]
    return save_run(rows, Config(), tmp_path / "results", "older", [])


def test_base_report(results, base, capsys):
    before = folder(results)
    out, err = run(capsys, "report", results, "--base", base)
    text = (results.parent / "try-minus-older.txt").read_text(encoding="utf-8")
    assert out.startswith(text) and text.splitlines()[0] == "try.csv minus older.csv" and err == ""
    assert titles(text) == ALL_TITLES and set(folder(results)) - set(before) == {"try-minus-older.txt"}
    assert "bm25 vs base bm25" in part(text, "mrr by type") and "hybrid vs bm25" not in text
    for title in ("averages", "failures by type", "times"):
        assert "base hybrid" in part(text, title)
    assert "nan" not in text and "None" not in text


# both runs were made with other settings, so the notes of both are there
def test_base_notes(results, capsys):
    rows = load_rows(results)
    new, old = [save_run(rows, Config(), results.parent, name, [f"note of {name}"]) for name in ("n", "o")]
    lines = run(capsys, "report", new, "--base", old).out.splitlines()
    assert lines[:7] == ["n.csv minus o.csv", "", "n.csv:", "    note of n", "", "o.csv:", "    note of o"]


def test_base(results, base, capsys):
    out, err = run(capsys, "report", results, "--base", base, "--metric", "mrr")
    assert out.splitlines()[0] == "try.csv minus older.csv" and err == ""
    assert "24 questions, 12 topics" in out and "hybrid vs bm25" not in out
    better, same = [next(line for line in out.splitlines() if line.startswith(name)) for name in ("bm25 vs base bm25", "hybrid vs base hybrid")]
    assert "+0.250 (+0.250 to +0.250)" in better and "+0.000 (+0.000 to +0.000)" in same


def test_base_the_other_way_round(results, base, capsys):
    out, _ = run(capsys, "report", base, "--base", results, "--metric", "mrr")
    assert "-0.250 (-0.250 to -0.250)" in out


def test_base_the_same_file(results, capsys):
    out, _ = run(capsys, "report", results, "--base", results, "--metric", "mrr")
    assert "+0.000 (+0.000 to +0.000)" in out and "nan" not in out and "+0.250" not in out


@pytest.mark.parametrize("metric", list(METRICS))
@pytest.mark.parametrize("by", list(GROUPS))
def test_base_every_metric_and_group(results, base, capsys, metric, by):
    out, _ = run(capsys, "report", results, "--base", base, "--metric", metric, "--by", by)
    assert "vs base" in out and "nan" not in out and "None" not in out


def test_base_no_file(results, tmp_path, capsys):
    assert "nothing.csv" in fails(capsys, "report", results, "--base", tmp_path / "nothing.csv")


def test_base_is_not_results(results, capsys):
    assert "try.yaml is not a csv" in fails(capsys, "report", results, "--base", results.with_suffix(".yaml"))


def test_base_with_other_questions(results, tmp_path, capsys):
    fewer = [r for r in load_rows(results) if r["qid"] != "q005"]
    other = save_run(fewer, Config(), tmp_path / "results", "fewer", [])
    assert "q005" in fails(capsys, "report", results, "--base", other)


def test_loads_no_models(results):
    code = "from rag_fs.cli import main\nmain(['report', sys.argv[1]])"
    assert loaded_after(["sentence_transformers", "torch", "pandas", "rag_fs.ingest.pipeline"], code, results) == "[]"


# scipy.stats is slow to load: the other commands should not wait for it
def test_the_statistics_load_only_here():
    assert loaded_after(["scipy.stats", "rag_fs.eval.compare"], "import rag_fs.cli") == "[]"


# ---------- the failures ----------

@pytest.fixture
def lost(tmp_path):
    rows = []
    for i in range(12):
        kind = "lexical" if i % 2 else "prose"
        rows += [row(i, "bm25", 0, 1.0, kind), row(i, "bm25", 1, 0.0 if i == 4 else 1.0, kind)]
    rows[2] |= {"rr": 0.0, "hit_5": 0, "recall": 0, "pool_rank": None}
    return save_run(rows, Config(), tmp_path / "results", "try", [])


def test_failures(lost, capsys):
    text = run(capsys, "report", lost).out
    by_type, by_quality = part(text, "failures by type"), part(text, "failures by quality")
    lines = [line.split() for line in by_type.splitlines()]
    assert ["bm25", "1", "(8%)", "1", "0", "0"] in lines and ["bm25+rerank", "1", "(8%)", "0", "0", "1"] in lines
    assert "prose, 6 questions" in by_type and "lexical, 6 questions" in by_type
    assert "bm25, not found: q001" in by_type and "bm25+rerank, lost by rerank: q004" in by_type
    assert "clean, 8 questions" in by_quality and "flagged, 4 questions" in by_quality and "q001" not in by_quality


@pytest.mark.parametrize("by, groups", [("type", ["prose", "lexical"]), ("language", ["el", "en"]), ("key-term", ["content"]),
                                        ("quality", ["clean", "flagged"]), ("file-type", [".pdf", "mixed"])])
def test_failures_by(lost, capsys, by, groups):
    out, _ = run(capsys, "report", lost, "--by", by)
    found = [line.split(",")[0] for line in out.splitlines() if " questions " in line and "failed" in line]
    assert found == ["all", *groups] and set(GROUPS) == {"type", "language", "key-term", "quality", "file-type"}


# ---------- the times ----------

def test_times(results, capsys):
    text = part(run(capsys, "report", results).out, "times")
    lines = [line.split() for line in text.splitlines()]
    assert "24 questions" in text and "rerank" not in text       # it never ran, so its cells in the csv are empty
    for line in (["bm25", "bm25", "1.0", "1.0"], ["bm25", "total", "5.0", "5.0"], ["hybrid", "total", "5.0", "5.0"]):
        assert lines.count(line) == 1
