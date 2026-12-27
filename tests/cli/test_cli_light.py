# the commands start fast: the slow libraries are loaded only by the commands that need them (D135)
import pytest

from helpers.cli import loaded_after, run, setup


# what reads files, and the model library (torch, seconds to load)
READ_FILES = ["pandas", "pytesseract", "PIL", "pymupdf", "openpyxl", "docx", "pptx", "bs4", "libarchive", "tree_sitter",
              "rag_fs.ingest.parsers", "rag_fs.ingest.pipeline", "rag_fs.ingest.chunker", "rag_fs.ingest.code_splitter"]
MODEL = ["sentence_transformers", "torch", "transformers", "rag_fs.index.embedder", "rag_fs.index.vector_cache"]
RUN = "from rag_fs.cli import main\nmain([sys.argv[1], sys.argv[-1], *sys.argv[2:-1]])"


def test_import_is_light():
    assert loaded_after(READ_FILES + MODEL, "import rag_fs.cli") == "[]"


@pytest.mark.parametrize("args", [["index"], ["search", "retriever"], ["search"], ["search", "retriever", "--text"], ["sizes"]])
def test_index_and_search_are_light(indexed, args):
    assert loaded_after(READ_FILES + MODEL, RUN, *args, indexed) == "[]"


# bm25 from the flag, with a yaml that would use the model
def test_bm25_flag_is_light(here, capsys):
    yaml_file = setup(here)
    run(capsys, "index", yaml_file)
    assert loaded_after(READ_FILES + MODEL, RUN, "search", "retriever", "--mode", "bm25", yaml_file) == "[]"


# the chunk command reads documents, but needs no model; here it stops because there are no documents
def test_chunk_does_not_load_the_model(here):
    code = "from rag_fs.cli import main\ntry:\n    main([sys.argv[1], sys.argv[-1]])\nexcept SystemExit:\n    pass"
    assert loaded_after(MODEL, code, "chunk", setup(here)) == "[]"


# the list above is right: a command that reads files does load them
def test_read_files_names():
    assert loaded_after(READ_FILES, "import rag_fs.ingest.pipeline, rag_fs.ingest.chunker") == repr(READ_FILES)
