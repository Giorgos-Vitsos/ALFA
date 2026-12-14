import pytest

from rag_fs.ingest.cache import open_cache
from rag_fs.ingest.parsers import PARSERS


@pytest.fixture
def db(tmp_path):
    return open_cache(tmp_path / "data" / "cache.db")


# the readers of .txt and .md count the files they really read
@pytest.fixture
def reads(monkeypatch):
    names = []
    for ext, reader in ((".txt", PARSERS[".txt"]), (".md", PARSERS[".md"])):
        def counted(path, reader=reader):
            names.append(path.name)
            return reader(path)
        monkeypatch.setitem(PARSERS, ext, counted)
    return names
