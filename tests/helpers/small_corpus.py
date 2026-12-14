# a small made-up corpus for the retriever: known questions with hand-picked vectors, no model
import time
from pathlib import Path

import numpy as np

from rag_fs.config import RetrievalConfig
from rag_fs.models import Chunk


#          path                  start end  text                               vector (animal, vehicle, food, other)
CORPUS = [("notes/cats.txt",      0,   26, "the cat sleeps on the sofa",       [1.0, 0.0, 0.0, 0.0]),
          ("notes/cats.txt",      27,  47, "a cat and a dog play",             [0.9, 0.0, 0.0, 0.1]),
          ("notes/cars.txt",      0,   19, "the red car is fast",              [0.0, 1.0, 0.0, 0.0]),
          ("notes/trains.txt",    0,   23, "the train leaves at noon",         [0.0, 0.8, 0.0, 0.2]),
          ("notes/food.md",       0,   17, "pizza with cheese",                [0.0, 0.0, 1.0, 0.0]),
          ("greek/γάτα.txt",      0,   27, "η γάτα κοιμάται στον καναπέ",      [0.95, 0.0, 0.0, 0.05]),
          ("bin/tool.class",      0,   0,  "",                                 [0.0, 0.0, 0.0, 1.0])]
QUESTIONS = {"cat": [1.0, 0.0, 0.0, 0.0],
             "fast car": [0.0, 1.0, 0.0, 0.0],
             "pizza": [0.0, 0.0, 1.0, 0.0]}
OTHER = [0.0, 0.0, 0.0, 1.0]


def make_chunks():
    chunks = []
    for path, start, end, text, _ in CORPUS:
        index_text = f"File: {path}\n{text}" if text else f"File: {path}"
        chunks.append(Chunk(chunk_id=f"{path}#{start}-{end}", file_path=Path(path), char_start=start,
                            char_end=end, text=text, index_text=index_text, content_type="text",
                            chunk_strategy="content_aware"))
    return chunks


CHUNKS = make_chunks()
PATH_OF = {c.chunk_id: c.file_path for c in CHUNKS}


class FakeEmbedder:
    """Known question -> known vector; anything else -> the 'other' vector. Remembers every call."""

    def __init__(self, sleep: float = 0.0):
        self.calls: list[str] = []
        self.sleep = sleep

    def embed_query(self, text):
        self.calls.append(text)
        if self.sleep:
            time.sleep(self.sleep)
        return np.array(QUESTIONS.get(text, OTHER), dtype=np.float32)


class Spy:
    """Wraps an index, remembers the n of every search, can be slow."""

    def __init__(self, inner, sleep: float = 0.0):
        self.inner = inner
        self.ns: list[int] = []
        self.queries: list = []
        self.sleep = sleep

    def search(self, query, n=10):
        self.ns.append(n)
        self.queries.append(query)
        if self.sleep:
            time.sleep(self.sleep)
        return self.inner.search(query, n)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def config(**changes):
    values = {"retriever": "hybrid", "pool_size": 30, "top_k": 5, "rrf_k": 60}
    values.update(changes)
    return RetrievalConfig(**values)


def ids(hits):
    return [h.chunk_id for h in hits]
