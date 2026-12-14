# warnings go to the terminal as plain messages
import logging
import os
import subprocess
import sys
import tomllib
from importlib import import_module
from pathlib import Path

import pytest

from helpers.cli import cli
from rag_fs.ingest import pipeline
from rag_fs.logs import show_warnings


# a new process: the root logger has no handlers yet; pytest adds its own while a test runs,
# so the test empties them itself, and they come back after it
@pytest.fixture
def clean_root(monkeypatch):
    def empty():
        monkeypatch.setattr(logging.root, "handlers", [])
        monkeypatch.setattr(logging.root, "level", logging.WARNING)
    return empty


# a warning first clears the progress line, so it starts on its own line and the next count is drawn again below it
def test_warning_clears_the_progress_line(clean_root, capsys):
    clean_root()
    show_warnings()
    print("\r\033[Kread 46/1859 files", end="", file=sys.stderr)
    logging.getLogger("rag_fs.ingest.parsers").warning("cannot parse a.txt: not a text file")
    assert capsys.readouterr().err == "\r\033[Kread 46/1859 files\r\033[Kcannot parse a.txt: not a text file\n"


# only the message: no level or logger name in front of it
def test_warning_is_only_the_message(clean_root, capsys):
    clean_root()
    show_warnings()
    logging.getLogger("anything").warning("μήνυμα")
    assert capsys.readouterr().err.endswith("\033[Kμήνυμα\n")


def test_info_is_not_shown(clean_root, capsys):
    clean_root()
    show_warnings()
    logging.getLogger("anything").info("μήνυμα")
    assert capsys.readouterr().err == ""


# the files are read in other processes (forkserver), which start without the settings of the main one
def test_workers_show_warnings_the_same_way(clean_root, capsys, monkeypatch):
    clean_root()
    monkeypatch.setattr(pipeline.os, "nice", lambda value: 0)
    pipeline.start_new_process()
    logging.getLogger("rag_fs.ingest.parsers").warning("cannot parse a.txt: not a text file")
    assert capsys.readouterr().err == "\r\033[Kcannot parse a.txt: not a text file\n"


# the command line sets it up before anything is read
def test_cli_shows_warnings_the_same_way(clean_root, capsys):
    clean_root()
    with pytest.raises(SystemExit):
        cli("show")
    capsys.readouterr()
    logging.getLogger("rag_fs.ingest.parsers").warning("w")
    assert capsys.readouterr().err == "\r\033[Kw\n"


# --- the messages of the model libraries (loading bars, notes) do not fill the terminal ---

LIBRARY_MESSAGES = """
import logging
from rag_fs.logs import show_warnings
show_warnings()
from transformers.utils import logging as hf
from tqdm import tqdm
hf.get_logger("transformers.modeling_utils").warning("a note of transformers")
logging.getLogger("sentence_transformers.base").warning("a note of sentence_transformers")
list(hf.tqdm(range(3), desc="Loading weights"))
list(tqdm(range(3), desc="Loading shards"))
logging.getLogger("sentence_transformers.base").error("a real error")
logging.getLogger("rag_fs.index").warning("a warning of ours")
"""


# what the libraries print in a new process that starts like the command line
def library_messages(**env):
    clean = {k: v for k, v in os.environ.items() if k not in ("TRANSFORMERS_VERBOSITY", "TQDM_DISABLE")}
    return subprocess.run([sys.executable, "-c", LIBRARY_MESSAGES], env={**clean, **env}, capture_output=True, check=True).stderr.decode()


# errors and our own warnings are still shown
def test_notes_and_bars_of_the_libraries_are_hidden():
    assert library_messages() == "\r\033[Ka real error\n\r\033[Ka warning of ours\n"


# someone who looks for a problem can have them back
def test_the_bars_come_back_if_asked():
    shown = library_messages(TQDM_DISABLE="", TRANSFORMERS_VERBOSITY="warning")
    assert "Loading shards" in shown and "a note of transformers" in shown


# --- the command "alfa" ---

# the command of pyproject.toml is the command line
def test_alfa_is_the_command_line():
    scripts = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    module, name = scripts["alfa"].split(":")
    assert getattr(import_module(module), name) is import_module("rag_fs.cli").main
