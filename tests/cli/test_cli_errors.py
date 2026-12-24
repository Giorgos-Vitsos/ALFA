# what the user did wrong is one message at the end of the usage, in every command, never a traceback
import pytest

from helpers.cli import bm25_setup, cli, fails
from rag_fs import cli as module

WITH_A_YAML = ["ingest", "freeze", "chunk", "index", "embed", "search", "ask", "label", "eval", "tune"]


@pytest.mark.parametrize("command", WITH_A_YAML)
@pytest.mark.parametrize("text, name", [
    ("retrieval:\n  top_k: 0\n", "top_k"), ("retrieval:\n  top_kk: 5\n", "top_kk"), ("chucking:\n  overlap: 0.4\n", "chucking"),
    ("retrieval: [1\n", "exp.yaml"),
])
def test_wrong_yaml(here, capsys, command, text, name):
    (here / "exp.yaml").write_text(text, encoding="utf-8")
    err = fails(capsys, command, here / "exp.yaml")
    assert name in err and "exp.yaml" in err and "Traceback" not in err


@pytest.mark.parametrize("command", WITH_A_YAML)
def test_no_yaml(here, capsys, command):
    assert "nothing.yaml" in fails(capsys, command, here / "nothing.yaml")


@pytest.mark.parametrize("command, first", [
    ("chunk", "run ingest"), ("label", "run ingest"), ("index", "run chunk"), ("embed", "run chunk"), ("search", "run chunk"), ("eval", "with label"),
])
def test_nothing_was_run_before(here, capsys, command, first):
    (here / "exp.yaml").write_text("", encoding="utf-8")
    assert first in fails(capsys, command, here / "exp.yaml")


# only the errors that the user can fix are a message: a bug in the code still shows where it is
def test_a_bug_is_not_hidden(here, monkeypatch):
    def broken(args):
        raise ValueError("a bug")
    monkeypatch.setattr(module, "run_index", broken)
    with pytest.raises(ValueError, match="a bug"):
        cli("index", bm25_setup(here))
