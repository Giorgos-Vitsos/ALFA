import sys
import types

import pytest

from helpers.cli import bm25_setup, run, setup
from helpers.models import FakeCrossEncoder, FakeSentenceTransformer


# the program finds the fake model where it looks for the real library
@pytest.fixture
def fake(monkeypatch):
    FakeSentenceTransformer.forget()
    FakeSentenceTransformer.missing = set()
    FakeSentenceTransformer.stop_after = None
    library = types.ModuleType("sentence_transformers")
    library.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    return FakeSentenceTransformer


@pytest.fixture
def cross(fake, monkeypatch):
    FakeCrossEncoder.made, FakeCrossEncoder.calls, FakeCrossEncoder.missing = [], [], set()
    monkeypatch.setattr(sys.modules["sentence_transformers"], "CrossEncoder", FakeCrossEncoder, raising=False)
    return FakeCrossEncoder


# a yaml whose chunks are already indexed and embedded
@pytest.fixture
def ready(here, fake, capsys):
    yaml_file = setup(here)
    run(capsys, "index", yaml_file)
    run(capsys, "embed", yaml_file)
    fake.forget()
    return yaml_file


# the same for BM25 only: indexed, and no model is needed
@pytest.fixture
def indexed(here, capsys):
    yaml_file = bm25_setup(here)
    run(capsys, "index", yaml_file)
    return yaml_file
