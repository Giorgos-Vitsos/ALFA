# a stand-in for the model library: no download, no graphics card, a vector made from the words of each text
import re

import numpy as np

DIM = 8
PROMPTS = {"query": "q: ", "document": "d: "}


def vector_of(text):
    vector = np.zeros(DIM)
    for word in re.findall(r"\w+", text.lower()):
        vector[sum(map(ord, word)) % (DIM - 1)] += 1
    vector[DIM - 1] = 0.5
    return vector


# what was loaded and what was asked is kept on the class, because the program makes the model by itself
class FakeSentenceTransformer:
    made: list = []
    encoded: list = []
    missing: set = set()
    stop_after = None

    def __init__(self, name, device=None, local_files_only=False):
        if name in FakeSentenceTransformer.missing:
            raise OSError("not in the cache")
        FakeSentenceTransformer.made.append((name, device, local_files_only))
        self.prompts = dict(PROMPTS)
        self.max_seq_length = 512
        self.device = "cpu"

    @classmethod
    def forget(cls):
        cls.made, cls.encoded = [], []

    def half(self):
        return self

    def get_embedding_dimension(self):
        return DIM

    def encode(self, texts, prompt=None, batch_size=32, show_progress_bar=None, **settings):
        if FakeSentenceTransformer.stop_after is not None and len(FakeSentenceTransformer.encoded) >= FakeSentenceTransformer.stop_after:
            raise KeyboardInterrupt
        FakeSentenceTransformer.encoded.append({"texts": list(texts), "prompt": prompt, "batch_size": batch_size})
        return np.array([vector_of(t) for t in texts])


def encoded_texts(fake):
    return [text for call in fake.encoded for text in call["texts"]]


# the same for the reranker: the longest text first, whatever the question; a test can put its own score_of
class FakeCrossEncoder:
    made: list = []
    calls: list = []
    missing: set = set()
    score_of = staticmethod(len)

    def __init__(self, name, device=None, local_files_only=False):
        if name in FakeCrossEncoder.missing:
            raise OSError("not in the cache")
        FakeCrossEncoder.made.append((name, device, local_files_only))
        self.max_seq_length = 8192
        self.device = "cpu"

    def half(self):
        return self

    def predict(self, pairs, batch_size=32, show_progress_bar=None, **_):
        FakeCrossEncoder.calls.append(list(pairs))
        return np.array([self.score_of(text) for _, text in pairs], dtype=np.float32)
