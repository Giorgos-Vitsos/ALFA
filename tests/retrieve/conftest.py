import numpy as np
import pytest

from helpers.small_corpus import CHUNKS, CORPUS
from rag_fs.index.store import SearchIndex
from rag_fs.index.vectors import VectorIndex


@pytest.fixture(scope="module")
def index():
    return SearchIndex.build(CHUNKS)


@pytest.fixture(scope="module")
def vectors():
    return VectorIndex.build(CHUNKS, np.array([row[4] for row in CORPUS], dtype=np.float32))
