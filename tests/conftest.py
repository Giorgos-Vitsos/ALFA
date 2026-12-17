# fixtures that tests of more than one folder use; the functions they share are in helpers/
import pytest

from rag_fs.ingest import pipeline
from rag_fs.ingest.parsers import OCR_PARSERS, PARSERS

from helpers.llm_server import running_server


# the test runs inside its own folder, so the default paths (data/...) never touch the real ones
@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


# the workers start as a copy of this process, so they have what the test changed in it (a clean process would not)
@pytest.fixture
def fork(monkeypatch):
    monkeypatch.setattr(pipeline, "START_METHOD", "fork")


# the readers of .txt, .md and .pdf write the names of the files they really read in a file,
# because they run in other processes
@pytest.fixture
def logged(fork, monkeypatch, tmp_path):
    log = tmp_path / "reads.log"
    log.touch()

    def logger(reader):
        def logged_reader(path, *args):
            with open(log, "a", encoding="utf-8") as f:
                f.write(path.name + "\n")
            return reader(path, *args)
        return logged_reader

    monkeypatch.setitem(PARSERS, ".txt", logger(PARSERS[".txt"]))
    monkeypatch.setitem(PARSERS, ".md", logger(PARSERS[".md"]))
    monkeypatch.setitem(OCR_PARSERS, ".pdf", logger(lambda path, ocr: ("Κείμενο από OCR.", True)))
    return lambda: log.read_text(encoding="utf-8").split()


# a small server in the place of the LLM program, see helpers/llm_server.py
@pytest.fixture
def llm_server():
    with running_server() as server:
        yield server
