# where the saved files are, and what the user reads when one is missing
from dataclasses import replace

import pytest

from helpers.chunks import chunk, document
from helpers.cli import WORDS, bm25_setup, cli
from rag_fs.config import ChunkingConfig, Config, IndexConfig, IngestConfig, load_config
from rag_fs.models import UserError, save_jsonl
from rag_fs.saved import (check_chunks, chunks_path, index_path, load_chunks, load_documents, load_search, log_question,
                          sizes, vectors_path)


@pytest.fixture
def config(tmp_path):
    return Config(ingest=IngestConfig(documents=str(tmp_path / "documents.jsonl")), chunking=ChunkingConfig(chunks_dir=str(tmp_path / "chunks")),
                  index=IndexConfig(folder=str(tmp_path / "index")))


# the two strategies never share a file, or the results of one would be written over the other
def test_every_strategy_has_its_own_files(config):
    naive = replace(config, chunking=replace(config.chunking, strategy="naive"))
    paths = [where(c) for c in (config, naive) for where in (chunks_path, index_path, vectors_path)]
    assert [p.name for p in paths] == ["chunks-content_aware.jsonl", "index-content_aware.pkl", "vectors-content_aware.pkl",
                                       "chunks-naive.jsonl", "index-naive.pkl", "vectors-naive.pkl"]


def test_missing_files_say_what_to_run(config):
    with pytest.raises(UserError, match="run ingest first"):
        load_documents(config)
    for read in (check_chunks, load_chunks):
        with pytest.raises(UserError, match="run chunk first"):
            read(config)


def test_what_was_saved_comes_back(config):
    save_jsonl([document("text")], config.ingest.documents)
    save_jsonl([chunk("a")], chunks_path(config))
    assert load_documents(config) == [document("text")] and load_chunks(config) == [chunk("a")]


def test_log_question(tmp_path):
    path = tmp_path / "new" / "queries.txt"
    log_question("πόσο ήταν το ρεύμα;", str(path))
    log_question("rent", str(path))
    assert path.read_text(encoding="utf-8") == "πόσο ήταν το ρεύμα;\nrent\n"


def test_no_log(here):
    log_question("rent", "")
    assert list(here.iterdir()) == []


# --- sizes: how many bytes each saved file is, None when it is not there ---

NAMES = ["documents", "chunks", "index", "vectors", "ingest cache", "vector cache"]


def sized(tmp_path, strategy="content_aware"):
    return Config(ingest=IngestConfig(documents=str(tmp_path / "documents.jsonl"), cache=str(tmp_path / "cache.db")),
                  chunking=ChunkingConfig(strategy=strategy, chunks_dir=str(tmp_path / "chunks")),
                  index=IndexConfig(folder=str(tmp_path / "index"), vector_cache=str(tmp_path / "vectors.db")))


def test_sizes(tmp_path):
    config = sized(tmp_path)
    assert list(sizes(config).items()) == [(name, None) for name in NAMES] and list(tmp_path.iterdir()) == []
    paths = [tmp_path / "documents.jsonl", chunks_path(config), index_path(config), vectors_path(config), tmp_path / "cache.db", tmp_path / "vectors.db"]
    for size, path in enumerate(paths):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x" * size * 1000)
    assert list(sizes(config).items()) == [(name, size * 1000) for size, name in enumerate(NAMES)]     # an empty file is 0, not None


def test_sizes_of_the_strategy_of_the_yaml(tmp_path):
    chunks_path(sized(tmp_path)).parent.mkdir()
    chunks_path(sized(tmp_path)).write_bytes(b"12345")
    assert sizes(sized(tmp_path))["chunks"] == 5 and sizes(sized(tmp_path, "naive"))["chunks"] is None


# --- load_search: everything that a search needs, from the files that the yaml names ---

@pytest.fixture
def searchable(here):
    yaml_file = bm25_setup(here)
    cli("index", yaml_file)
    return load_config(yaml_file)


def test_the_yaml_decides(searchable):
    retriever, mode, chunks = load_search(searchable, 3)
    assert (mode, retriever.config.top_k, retriever.config.rerank) == ("bm25", 3, False)
    assert chunks == {c.chunk_id: c for c in WORDS}
    assert [hit.chunk_id for hit in retriever.search("rent", mode).final] == ["money.txt#0-10"]


# the texts take time on many files, so they are read only when somebody needs them
def test_without_the_chunks(searchable):
    assert load_search(searchable, 3, need_chunks=False)[2] == {}


# a pool smaller than what is shown would hide results
@pytest.mark.parametrize("top_k, pool_size", [(5, 30), (50, 50)])
def test_the_pool_is_never_smaller_than_top_k(searchable, top_k, pool_size):
    assert load_search(searchable, top_k)[0].config.pool_size == pool_size


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_no_vectors(searchable, mode):
    with pytest.raises(UserError, match="run embed first"):
        load_search(searchable, 3, mode)


def test_older_index(searchable, here):
    with open(here / "out" / "chunks" / "chunks-content_aware.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(UserError, match="index"):
        load_search(searchable, 3)
