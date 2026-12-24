# the yaml settings: defaults, what a yaml changes, and wrong values
import logging
from dataclasses import fields
from pathlib import Path

import pytest

from helpers.cases import cases
from rag_fs.config import (
    ChunkingConfig, Config, CorpusConfig, IngestConfig, LLMConfig, load_config, merge_list, MODES, RetrievalConfig,
)


# the settings of a yaml with this text
def loaded(tmp_path, text):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text(text, encoding="utf-8")
    return load_config(yaml_file)


# the defaults live in config.py, so Config() works without any yaml file
def test_defaults_need_no_yaml():
    config = Config()
    assert config.seed == 14
    assert config.chunking.strategy == "content_aware"


# an empty yaml changes nothing
def test_empty_yaml_gives_all_defaults(tmp_path):
    assert loaded(tmp_path, "") == Config()


def example_settings(tmp_path):  # example.yaml as if the user removed "# " from every setting
    lines = []
    for line in Path("configs/example.yaml").read_text(encoding="utf-8").splitlines():
        if not line.startswith("##"):
            lines.append(line.removeprefix("# "))
    yaml_file = tmp_path / "all.yaml"
    yaml_file.write_text("\n".join(lines), encoding="utf-8")
    return load_config(yaml_file)


# the example only explains, so as it is it must change nothing
def test_example_yaml_changes_nothing():
    assert load_config("configs/example.yaml") == Config()


# the values in the example are written by hand, so they must follow config.py
def test_example_yaml_shows_the_real_defaults(tmp_path):
    shown, default = example_settings(tmp_path), Config()
    samples = {"roots", "ignore_dirs", "ignore_globs"}  # these show how to write them, not the default
    assert shown.seed == default.seed
    for group in fields(Config):
        if group.name == "seed":
            continue
        for setting in fields(getattr(default, group.name)):
            if setting.name not in samples:
                assert getattr(getattr(shown, group.name), setting.name) == getattr(getattr(default, group.name), setting.name), setting.name


# add and remove in the example really work
def test_example_yaml_changes_the_ignore_lists(tmp_path):
    shown = example_settings(tmp_path).corpus
    assert "old_backups" in shown.ignore_dirs and ".vscode" not in shown.ignore_dirs and ".git" in shown.ignore_dirs
    assert "*.bak" in shown.ignore_globs and "*.log" not in shown.ignore_globs and "*.pem" in shown.ignore_globs


# a new setting must be explained too
def test_example_yaml_has_every_setting():
    text = Path("configs/example.yaml").read_text(encoding="utf-8")
    for group in fields(Config):
        assert f"\n# {group.name}:" in text, group.name
        if group.name == "seed":
            continue
        for setting in fields(getattr(Config(), group.name)):
            assert f"\n#   {setting.name}:" in text or f"also {setting.name}," in text, setting.name


# the quick start must load, and the folders it reads must exist
def test_quickstart_yaml_is_valid():
    config = load_config("configs/quickstart.yaml")
    assert config.corpus.roots and all(root.is_dir() for root in config.corpus.roots)


# a yaml only changes the values it lists, everything else keeps its default
def test_override_changes_only_what_it_mentions(tmp_path):
    config = loaded(tmp_path, "retrieval:\n  top_k: 10\n")

    assert config.retrieval.top_k == 10
    assert config.retrieval.rrf_k == Config().retrieval.rrf_k
    assert config.chunking == ChunkingConfig()


# roots come from the yaml as strings and must become Path objects
def test_roots_are_converted_to_path(tmp_path):
    config = loaded(tmp_path, "corpus:\n  roots: [\"~/Documents\"]\n")

    assert len(config.corpus.roots) == 1
    assert isinstance(config.corpus.roots[0], Path)


# greek folder names in the yaml must not break (the file is read as utf-8)
def test_yaml_is_read_as_utf8(tmp_path):
    config = loaded(tmp_path, "corpus:\n  roots: [\"/data/Έγγραφα\"]\n")

    assert config.corpus.roots == [Path("/data/Έγγραφα")]


# a group missing from the yaml (here chunking) keeps its defaults
def test_missing_group_falls_back_to_defaults(tmp_path):
    config = loaded(tmp_path, "seed: 99\n")

    assert config.seed == 99
    assert config.chunking.strategy == "content_aware"


# a typo in the yaml must fail, not be ignored
@pytest.mark.parametrize("text, error", [("retrieval:\n  top_kk: 5\n", TypeError), ("chucking:\n  overlap: 0.4\n", ValueError),
                                         ("corpus:\n  ignore_globs:\n    ad: ['*.dic']\n", ValueError)],
                         ids=["setting", "group", "inside add and remove"])
def test_typo_in_the_yaml_fails(tmp_path, text, error):
    with pytest.raises(error):
        loaded(tmp_path, text)


# the ignore rules with markers and the sidecar patterns can be set in the yaml
def test_ignore_rules_from_yaml(tmp_path):
    yaml_file = tmp_path / "rules.yaml"
    yaml_file.write_text('corpus:\n  ignore_dirs_with:\n    dist: ["*.whl"]\n  ignore_sidecars: []\n')

    config = load_config(yaml_file)

    assert config.corpus.ignore_dirs_with == {"dist": ["*.whl"]}
    assert config.corpus.ignore_sidecars == []


# the OCR defaults: Greek and English, the languages installed with tesseract, 300 dpi
def test_ocr_defaults():
    ocr = Config().ocr
    assert ocr.languages == ["ell", "eng"]
    assert ocr.tessdata_dir == ""  # a folder here would not exist on other computers
    assert (ocr.dpi, ocr.min_confidence, ocr.min_chars, ocr.min_image_size) == (300, 60, 20, 300)


# the yaml can change the OCR languages and keep the rest
def test_ocr_settings_from_yaml(tmp_path):
    ocr = loaded(tmp_path, "ocr:\n  languages: [deu, eng]\n  dpi: 200\n").ocr

    assert ocr.languages == ["deu", "eng"]
    assert ocr.dpi == 200
    assert ocr.min_chars == 20


# the ingest has its own section: 2 worker processes by default, so the computer stays usable (D74)
def test_ingest_workers_default():
    assert Config().ingest == IngestConfig(workers=2)


def test_ingest_workers_from_yaml(tmp_path):
    assert loaded(tmp_path, "ingest:\n  workers: 8\n").ingest.workers == 8


# 0 or fewer workers would read nothing
@pytest.mark.parametrize("workers", [0, -1])
def test_ingest_workers_must_be_positive(workers):
    with pytest.raises(ValueError):
        IngestConfig(workers=workers)


# where the ingest keeps the cache and the documents: data/ by default (it is in .gitignore), or from the yaml
def test_ingest_paths(tmp_path):
    assert (IngestConfig().cache, IngestConfig().documents) == ("data/cache.db", "data/documents.jsonl")
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("ingest:\n  cache: other/c.db\n  documents: other/d.jsonl\n")
    ingest = load_config(yaml_file).ingest
    assert (ingest.cache, ingest.documents, ingest.workers) == ("other/c.db", "other/d.jsonl", 2)


# the chunker has two strategies: content_aware (the system) and naive (the ablation, D113)
@pytest.mark.parametrize("strategy", ["content_aware", "naive"])
def test_chunking_strategies(strategy, tmp_path):
    assert ChunkingConfig(strategy=strategy).strategy == strategy
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(f"chunking:\n  strategy: {strategy}\n")
    assert load_config(yaml_file).chunking.strategy == strategy


# any other name is a typo: it must stop the run, not silently chunk with something else
@pytest.mark.parametrize("strategy", ["semantic", "Naive", "content-aware", ""])
def test_chunking_strategy_must_be_known(strategy, tmp_path):
    with pytest.raises(ValueError):
        ChunkingConfig(strategy=strategy)
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(f"chunking:\n  strategy: '{strategy}'\n")
    with pytest.raises(ValueError):
        load_config(yaml_file)


# the chunk command writes its files in data/chunks/ by default, or where the yaml says (D113)
def test_chunks_dir(tmp_path):
    assert ChunkingConfig().chunks_dir == "data/chunks"
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("chunking:\n  chunks_dir: other/chunks\n")
    assert load_config(yaml_file).chunking.chunks_dir == "other/chunks"


# --- lists with defaults: a list replaces them, a dict with add/remove changes them (D126) ---

DEFAULTS = ["*.log", "*.tmp", ".env*"]
MERGE_CASES = {
    "a list replaces the defaults": (["*.dic"], ["*.dic"]),
    "an empty list": ([], []),
    "add goes after the defaults, in order": ({"add": ["*.dic", "*.bak"]}, [*DEFAULTS, "*.dic", "*.bak"]),
    "what is already there goes in once": ({"add": ["*.log", "*.dic", "*.dic"]}, [*DEFAULTS, "*.dic"]),
    "empty items are not added": ({"add": ["", "   ", "*.dic"]}, [*DEFAULTS, "*.dic"]),
    "remove keeps the rest in order": ({"remove": ["*.tmp"]}, ["*.log", ".env*"]),
    "add and remove": ({"add": ["*.dic"], "remove": ["*.log"]}, ["*.tmp", ".env*", "*.dic"]),
    "empty dict": ({}, DEFAULTS),
    # "add:" left empty in the yaml is None
    "empty add": ({"add": None}, DEFAULTS),
    "empty add and remove": ({"add": None, "remove": None}, DEFAULTS),
}


@cases("value, expected", MERGE_CASES)
def test_merge_list(value, expected):
    assert merge_list(DEFAULTS, value, "ignore_globs") == expected


# removing something that is not there warns but does not stop (after an update a default may be gone)
def test_merge_list_remove_unknown_warns(caplog):
    with caplog.at_level(logging.WARNING):
        result = merge_list(DEFAULTS, {"remove": ["*.lgo"]}, "ignore_globs")
    assert result == DEFAULTS
    assert "*.lgo" in caplog.text
    assert "ignore_globs" in caplog.text


# the same item in add and in remove is a contradiction
def test_merge_list_same_item_in_add_and_remove():
    with pytest.raises(ValueError):
        merge_list(DEFAULTS, {"add": ["*.dic"], "remove": ["*.dic"]}, "ignore_globs")


# any other key is a typo (added, delete), so it must fail; a single string would be read letter by letter,
# so only a list or a dict is allowed
@pytest.mark.parametrize("value", [{"added": ["*.dic"]}, {"add": ["*.dic"], "delete": ["*.log"]}, "*.dic", 5, {"add": "*.dic"}])
def test_merge_list_wrong_value(value):
    with pytest.raises(ValueError):
        merge_list(DEFAULTS, value, "ignore_globs")


# the defaults are never changed in place
def test_merge_list_does_not_change_defaults():
    defaults = list(DEFAULTS)
    merge_list(defaults, {"add": ["*.dic"], "remove": ["*.log"]}, "ignore_globs")
    assert defaults == DEFAULTS


# through the yaml: add/remove on ignore_globs and ignore_dirs, the rest of the corpus section as before
def test_yaml_add_remove_on_ignore_lists(tmp_path):
    defaults = CorpusConfig()
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(
        "corpus:\n"
        "  roots: [\"~/corpus\"]\n"
        "  ignore_globs:\n    add: ['*.dic']\n"
        "  ignore_dirs:\n    remove: ['node_modules']\n    add: [build-cache]\n"
    )

    corpus = load_config(yaml_file).corpus

    assert corpus.ignore_globs == defaults.ignore_globs + ["*.dic"]
    assert "node_modules" not in corpus.ignore_dirs
    assert corpus.ignore_dirs == [d for d in defaults.ignore_dirs if d != "node_modules"] + ["build-cache"]
    assert isinstance(corpus.roots[0], Path)
    assert corpus.ignore_dirs_with == defaults.ignore_dirs_with
    assert CorpusConfig().ignore_globs == defaults.ignore_globs


# through the yaml: a plain list still replaces the defaults
def test_yaml_plain_list_still_replaces(tmp_path):
    assert loaded(tmp_path, "corpus:\n  ignore_globs: ['*.dic']\n").corpus.ignore_globs == ["*.dic"]


# the snapshot of the frozen corpus goes in data/ by default, which is not in git (D127)
def test_snapshot_path(tmp_path):
    assert IngestConfig().snapshot == "data/corpus_manifest.json"
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("ingest:\n  snapshot: other/s.json\n")
    assert load_config(yaml_file).ingest.snapshot == "other/s.json"


def test_llm_defaults():
    llm = Config().llm
    assert (llm.provider, llm.base_url, llm.model, llm.api_key_env) == ("none", "", "", "")
    assert (llm.max_tokens, llm.temperature, llm.timeout) == (2048, 0, 300)


def test_llm_from_yaml(tmp_path):
    llm = loaded(tmp_path, """
llm:
  provider: server
  base_url: http://localhost:11434/v1
  model: small-model
  max_tokens: 100
  temperature: 0.7
  timeout: 5
""").llm
    assert (llm.base_url, llm.model) == ("http://localhost:11434/v1", "small-model")
    assert (llm.max_tokens, llm.temperature, llm.timeout) == (100, 0.7, 5)


@pytest.mark.parametrize("wrong, name", [
    ({"provider": "openai"}, "provider"),
    ({"base_url": ""}, "base_url"),
    ({"base_url": "localhost:11434/v1"}, "base_url"),  # without http://
    ({"base_url": "file:///home/user"}, "base_url"),
    ({"model": ""}, "model"),
    ({"model": None}, "model"),  # "model:" with nothing after it
    ({"max_tokens": 0}, "max_tokens"),
    ({"max_tokens": 1.5}, "max_tokens"),
    ({"timeout": 0}, "timeout"),
    ({"timeout": True}, "timeout"),
    ({"temperature": -0.1}, "temperature"),
    ({"temperature": 2.1}, "temperature"),
    ({"temperature": "0"}, "temperature"),
    ({"temperature": True}, "temperature"),
])
def test_llm_wrong_settings(wrong, name):
    with pytest.raises(ValueError, match=name):
        LLMConfig(**{"provider": "server", "base_url": "http://localhost:1/v1", "model": "m", **wrong})


def test_without_llm_the_address_is_not_needed():
    assert LLMConfig(provider="none", base_url="", model="").provider == "none"


# wrong numbers stop at the start, with the name of the setting (L99)
@pytest.mark.parametrize("name, value", [
    ("top_k", 0), ("top_k", -1), ("top_k", "five"), ("top_k", 5.5), ("top_k", True), ("pool_size", 0), ("pool_size", "30"),
    ("rrf_k", -1), ("rrf_k", 1.5), ("rerank", "yes"), ("rerank", 1), ("retriever", "BM25"), ("retriever", ""),
])
def test_retrieval_wrong_settings(name, value):
    with pytest.raises(ValueError, match=name):
        RetrievalConfig(**{name: value})


@pytest.mark.parametrize("retriever", MODES)
def test_retrieval_smallest_settings(retriever):
    RetrievalConfig(retriever=retriever, rerank=False, top_k=1, pool_size=1, rrf_k=0)
