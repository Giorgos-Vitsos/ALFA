# alfa compare: reads the csv of alfa eval and says which way of searching is better
import pytest

from helpers.cli import cli, fails, loaded_after, run
from rag_fs.config import Config
from rag_fs.eval.compare import COLUMNS, METRICS
from rag_fs.eval.run import save_run
from rag_fs.eval.stats import load_rows


def row(i, mode, rerank, rr, kind):
    return {"qid": f"q{i:03}", "topic_id": f"t{i // 2:02}", "split": "dev", "evidence_type": kind, "language": "el" if i % 2 else "en",
            "key_term_loc": "content" if kind == "lexical" else None, "chunk_strategy": "content_aware", "mode": mode, "rerank": rerank,
            "recall": 1, "hit_1": int(rr == 1), "hit_5": int(rr > 0), "rr": rr, "ndcg": rr, "pool_rank": 1, "final_rank": 1,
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
@pytest.mark.parametrize("by", list(COLUMNS))
def test_every_metric_and_group(results, capsys, metric, by):
    out, _ = run(capsys, "compare", results, "--metric", metric, "--by", by)
    assert metric in out and "nan" not in out and "None" not in out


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


def test_loads_no_models(results):
    code = "from rag_fs.cli import main\nmain(['compare', sys.argv[1]])"
    assert loaded_after(["sentence_transformers", "torch", "pandas", "rag_fs.ingest.pipeline"], code, results) == "[]"


# scipy.stats is slow to load: the other commands should not wait for it
def test_the_statistics_load_only_here():
    assert loaded_after(["scipy.stats", "rag_fs.eval.compare"], "import rag_fs.cli") == "[]"
