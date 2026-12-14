# the embed command (D143): the vectors of the chunks with the model of the yaml, saved next to the BM25 index
import re

import numpy as np
import pytest

from helpers.chunks import file_chunk
from helpers.cli import (
    CHUNKS, MODELS, SIGN, chunks_file, cli, fails, index_file, load_vectors, run, setup, vectors_file,
)
from helpers.models import PROMPTS, encoded_texts, vector_of
from rag_fs.config import Config, load_config
from rag_fs.index.embedder import ModelProfile, profile_for
from rag_fs.index.vector_cache import VectorCache, signature
from rag_fs.index.vectors import VectorIndex
from rag_fs.ingest.file_scanner import file_sha256


def expected(chunks):
    rows = np.array([vector_of(c.index_text) for c in chunks]).astype(np.float16).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def summary(out):
    found = re.fullmatch(r"Embedded (\d+) chunks, (\d+) new, with (\S+) \((\w+)\) in \d+\.\d s", out.strip())
    assert found, out
    return int(found[1]), int(found[2]), found[3], found[4]


# --- config ---

def test_vector_cache_default():
    assert Config().index.vector_cache == "data/vectors.db"


def test_vector_cache_from_yaml(here):
    yaml_file = setup(here, index_more="  vector_cache: other/v.db\n")
    assert load_config(yaml_file).index.vector_cache == "other/v.db"


# --- what it saves ---

def test_embed_saves(here, fake, capsys):
    run(capsys, "embed", setup(here))
    index = load_vectors(here)
    assert index.chunk_ids == [c.chunk_id for c in CHUNKS]
    assert index.file_paths == [str(c.file_path) for c in CHUNKS]
    assert np.allclose(index.matrix, expected(CHUNKS), atol=1e-6)


# the model sees index_text (with the file name), with the document prompt and the batch size of the yaml
def test_embeds_the_index_text(here, fake, capsys):
    run(capsys, "embed", setup(here))
    assert sorted(encoded_texts(fake)) == sorted(c.index_text for c in CHUNKS)
    assert {call["prompt"] for call in fake.encoded} == {"d: "}
    assert {call["batch_size"] for call in fake.encoded} == {3}


# the model of the yaml, on the device of the yaml, and never from the internet
def test_loads_the_model_of_the_yaml(here, fake, capsys):
    run(capsys, "embed", setup(here))
    assert fake.made == [("fake/model", "cpu", True)]


def test_embed_prints(here, fake, capsys):
    out = run(capsys, "embed", setup(here))
    assert summary(out.out) == (4, 4, "fake/model", "content_aware")
    assert "4/4" in out.err
    assert "embedded" not in out.out


def test_a_vector_finds_its_chunk(here, fake, capsys):
    run(capsys, "embed", setup(here))
    index = load_vectors(here)
    for c in CHUNKS:
        assert index.search(vector_of(c.index_text), 1)[0][0] == c.chunk_id


# --- the cache: what was embedded once is not embedded again ---

def test_again_uses_the_cache(here, fake, capsys):
    yaml_file = setup(here)
    run(capsys, "embed", yaml_file)
    first = load_vectors(here).matrix
    fake.encoded = []
    out = run(capsys, "embed", yaml_file)
    assert summary(out.out)[:2] == (4, 0)
    assert fake.encoded == []
    assert np.array_equal(load_vectors(here).matrix, first)


def test_default_cache_place(here, fake, capsys):
    run(capsys, "embed", setup(here))
    assert (here / "data" / "vectors.db").is_file()
    assert len(VectorCache(here / "data" / "vectors.db")) == 4


def test_cache_place_from_yaml(here, fake, capsys):
    run(capsys, "embed", setup(here, index_more="  vector_cache: other/v.db\n"))
    assert len(VectorCache(here / "other" / "v.db")) == 4
    assert not (here / "data").exists()


# the same text twice is embedded once, and both chunks get its vector
def test_same_text_twice(here, fake, capsys):
    chunks = [file_chunk("a.txt#0", "same words", "a.txt"), file_chunk("a.txt#1", "same words", "a.txt"), file_chunk("b.txt#0", "other", "b.txt")]
    out = run(capsys, "embed", setup(here, chunks=chunks))
    assert summary(out.out)[:2] == (3, 2)
    assert len(encoded_texts(fake)) == 2
    matrix = load_vectors(here).matrix
    assert np.array_equal(matrix[0], matrix[1])


def test_changed_chunks(here, fake, capsys):
    yaml_file = setup(here)
    run(capsys, "embed", yaml_file)
    old_source = file_sha256(chunks_file(here))
    changed = CHUNKS[:2] + [file_chunk("my notes.txt#0-30", "notes about the reranker", "my notes.txt"), file_chunk("new.txt#0", "kiwi", "new.txt")]
    setup(here, chunks=changed)
    fake.encoded = []
    out = run(capsys, "embed", yaml_file)
    assert summary(out.out)[:2] == (4, 2)
    assert sorted(encoded_texts(fake)) == sorted([changed[2].index_text, changed[3].index_text])
    index = load_vectors(here)
    assert index.chunk_ids == [c.chunk_id for c in changed]
    assert np.allclose(index.matrix, expected(changed), atol=1e-6)
    with pytest.raises(ValueError):
        VectorIndex.load(vectors_file(here), old_source, SIGN)


# each strategy has its own vectors; the same texts come from the cache
def test_one_per_strategy(here, fake, capsys):
    run(capsys, "embed", setup(here))
    fake.encoded = []
    out = run(capsys, "embed", setup(here, strategy="naive", name="naive.yaml"))
    assert summary(out.out)[:2] == (4, 0)
    assert summary(out.out)[3] == "naive"
    assert load_vectors(here, "naive").chunk_ids == load_vectors(here).chunk_ids


# another model in the yaml: all new vectors, its own label; the vectors of the first stay in the cache
def test_other_model(here, fake, capsys):
    run(capsys, "embed", setup(here))
    other = MODELS.replace("fake/model", "other/model")
    fake.encoded = []
    out = run(capsys, "embed", setup(here, models=other))
    assert summary(out.out)[:3] == (4, 4, "other/model")
    load_vectors(here, sign=signature(profile_for("other/model", PROMPTS)))
    with pytest.raises(ValueError, match="run embed"):
        load_vectors(here)
    assert len(VectorCache(here / "data" / "vectors.db")) == 8
    fake.encoded = []
    out = run(capsys, "embed", setup(here))                       # and back: nothing to embed
    assert summary(out.out)[:2] == (4, 0)


def test_no_chunks(here, fake, capsys):
    out = run(capsys, "embed", setup(here, chunks=[]))
    assert summary(out.out)[:2] == (0, 0)
    assert len(load_vectors(here)) == 0


# stopped half way (ctrl+c, the laptop sleeps): what was embedded is kept, the next run goes on from there
def test_stopped_half_way(here, fake, capsys):
    many = [file_chunk(f"f{i}.txt#0", f"word{i} text", f"f{i}.txt") for i in range(600)]
    yaml_file = setup(here, chunks=many)
    fake.stop_after = 1
    with pytest.raises(KeyboardInterrupt):
        run(capsys, "embed", yaml_file)
    assert not vectors_file(here).exists()
    assert 0 < len(VectorCache(here / "data" / "vectors.db")) < 600
    kept = len(VectorCache(here / "data" / "vectors.db"))
    fake.stop_after = None
    fake.encoded = []
    out = run(capsys, "embed", yaml_file)
    assert summary(out.out)[:2] == (600, 600 - kept)
    assert len(encoded_texts(fake)) == 600 - kept
    assert np.allclose(load_vectors(here).matrix, expected(many), atol=1e-6)


# --- errors: a message, not a traceback ---

def test_model_not_downloaded(here, fake, capsys):
    fake.missing = {"fake/model"}
    err = fails(capsys, "embed", setup(here))
    assert "fake/model" in err
    assert "Traceback" not in err
    assert not vectors_file(here).exists()
    assert not (here / "data").exists()


# no chunks: said at once, before the slow loading of the model
def test_no_chunks_file(here, fake, capsys):
    yaml_file = setup(here)
    chunks_file(here).unlink()
    err = fails(capsys, "embed", yaml_file)
    assert "chunk" in err.lower()
    assert fake.made == []
    assert not (here / "data").exists()


# --- embed and index do not touch each other ---

def test_embed_does_not_make_the_bm25_index(here, fake, capsys):
    run(capsys, "embed", setup(here))
    assert not index_file(here).exists()


def test_index_does_not_embed(here, fake, capsys):
    cli("index", setup(here))
    assert fake.made == []
    assert not vectors_file(here).exists()


def test_embed_keeps_the_bm25_index(here, fake, capsys):
    yaml_file = setup(here)
    cli("index", yaml_file)
    bm25 = index_file(here).read_bytes()
    run(capsys, "embed", yaml_file)
    assert index_file(here).read_bytes() == bm25


# --- the commands: a new embedder setting means new vectors ---

def with_limit(models, limit):
    return models + f"  embedding_max_tokens: {limit}\n"


def test_embed_again_with_another_setting(here, fake, capsys):
    run(capsys, "embed", setup(here))
    fake.encoded = []
    out = run(capsys, "embed", setup(here, models=with_limit(MODELS, 256)))
    assert summary(out.out)[:2] == (4, 4)                   # nothing from the cache: other vectors
    assert sorted(encoded_texts(fake)) == sorted(c.index_text for c in CHUNKS)
    load_vectors(here, sign=signature(ModelProfile("fake/model", "q: ", "d: ", 256)))
    fake.encoded = []
    out = run(capsys, "embed", setup(here))                        # back to the default: all in the cache
    assert summary(out.out)[:2] == (4, 0)


def test_the_default_written_in_the_yaml_is_the_same(here, fake, capsys):
    run(capsys, "embed", setup(here))
    fake.encoded = []
    out = run(capsys, "embed", setup(here, models=with_limit(MODELS, 2048)))
    assert summary(out.out)[:2] == (4, 0)


def test_search_with_another_setting_says_embed(here, fake, capsys):
    yaml_file = setup(here)
    cli("index", yaml_file)
    run(capsys, "embed", yaml_file)
    other = setup(here, models=with_limit(MODELS, 256), name="other.yaml")
    err = fails(capsys, "search", other, "retriever", "--mode", "dense")
    assert "run embed" in err
    assert "Traceback" not in err


def test_search_after_embed_with_the_new_setting(here, fake, capsys):
    yaml_file = setup(here, models=with_limit(MODELS, 256))
    cli("index", yaml_file)
    run(capsys, "embed", yaml_file)
    assert "1. " in run(capsys, "search", yaml_file, "retriever", "--mode", "dense").out


def test_bad_setting_stops_the_command(here, fake, capsys):
    yaml_file = setup(here, models=MODELS + "  embedding_max_tokens: 0\n")
    with pytest.raises((ValueError, SystemExit)):
        cli("embed", yaml_file)
    assert fake.made == []
