# running the commands as a user does, on a yaml and files made inside the folder of the test
import io
import re
import subprocess
import sys

import pytest

from helpers.chunks import chunk, file_chunk
from helpers.files import write
from helpers.models import PROMPTS
from rag_fs.cli import main
from rag_fs.index.embedder import profile_for
from rag_fs.index.store import SearchIndex
from rag_fs.index.vector_cache import signature
from rag_fs.index.vectors import VectorIndex
from rag_fs.ingest.file_scanner import file_sha256
from rag_fs.models import save_jsonl


def cli(*argv):
    main([str(a) for a in argv])


# runs a command, gives what it printed: (out, err)
def run(capsys, *argv):
    cli(*argv)
    return capsys.readouterr()


# the command stops with the error of argparse (exit 2) and a message for the user, not a traceback
def fails(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        cli(*argv)
    assert e.value.code == 2
    return capsys.readouterr().err


# which of these modules are loaded in a new python after it runs the code
def loaded_after(modules, code, *args):
    code = "import sys\n" + code + f"\nprint([m for m in {modules!r} if m in sys.modules], file=sys.stderr)"
    done = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, input="rent\n")
    assert done.returncode == 0, done.stderr
    return done.stderr.strip().splitlines()[-1]


# --- ingest: a corpus and a yaml that reads it ---

# the cache goes to out/data, the documents to out/docs
def corpus_setup(tmp_path, files, workers=1):
    root = write(tmp_path / "corpus", files)
    data = tmp_path / "out" / "data"
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(f"corpus:\n  roots: [\"{root.as_posix()}\"]\n"
                         f"ingest:\n  workers: {workers}\n  cache: \"{(data / 'cache.db').as_posix()}\"\n"
                         f"  documents: \"{(data.parent / 'docs' / 'documents.jsonl').as_posix()}\"\n", encoding="utf-8")
    return root, data, yaml_file


# --- index, embed and search: chunks as the chunk command saves them, and a yaml that names them ---

CHUNKS = [file_chunk("σχολή/πτυχιακή.docx#0-20", "Η πτυχιακή μου δουλεύει", "σχολή/πτυχιακή.docx"),
          file_chunk("src/retriever.py#0-40", "the retriever finds chunks", "src/retriever.py"),
          file_chunk("my notes.txt#0-30", "notes about the retriever", "my notes.txt"),
          file_chunk("empty.pdf#0-0", "", "empty.pdf")]
MODELS = "models:\n  embedding: fake/model\n  device: cpu\n  batch_size: 3\n"
MODELS2 = MODELS + "  reranker: fake/reranker\n"  # with a reranker
SIGN = signature(profile_for("fake/model", PROMPTS))


# the reranker is off unless a test asks for it (its own tests are in test_cli_rerank.py)
def setup(here, chunks=CHUNKS, strategy="content_aware", models=MODELS, index_more="", name="exp.yaml", retrieval="  rerank: false\n"):
    folder = here / "out" / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    save_jsonl(chunks, folder / f"chunks-{strategy}.jsonl")
    yaml_file = here / name
    yaml_file.write_text(f"ingest:\n  workers: 1\nchunking:\n  strategy: {strategy}\n  chunks_dir: \"{folder.as_posix()}\"\n"
                         f"index:\n  folder: \"{(here / 'out' / 'index').as_posix()}\"\n{index_more}{models}"
                         + ("retrieval:\n" + retrieval if retrieval else ""), encoding="utf-8")
    return yaml_file


# the same for the tests of BM25: no models, and BM25 as the default (without it the default is hybrid, D147)
WORDS = [chunk("σχολή/πτυχιακή.docx#0-20", "Η πτυχιακή μου δουλεύει", "σχολή/πτυχιακή.docx"),
         chunk("src/retriever.py#0-40", "the retriever finds chunks, retriever", "src/retriever.py"),
         chunk("my notes.txt#0-30", "notes about the retriever and other long things of the project", "my notes.txt"),
         chunk("money.txt#0-10", "budget_2024.xlsx\nrent food", "money.txt")]
SAME_WORDS = [chunk(f"c{i:02}", "same words") for i in range(50)]


def bm25_setup(here, chunks=WORDS, **changes):
    return setup(here, chunks, models="", retrieval="  retriever: bm25\n  rerank: false\n", **changes)


# one more setting for the search, in a yaml that setup made
def with_retrieval(yaml_file, setting):
    text = yaml_file.read_text(encoding="utf-8")
    assert "retrieval:\n" in text
    yaml_file.write_text(text.replace("retrieval:\n", f"retrieval:\n  {setting}\n"), encoding="utf-8")
    return yaml_file


def chunks_file(here, strategy="content_aware"):
    return here / "out" / "chunks" / f"chunks-{strategy}.jsonl"


def index_file(here, strategy="content_aware"):
    return here / "out" / "index" / f"index-{strategy}.pkl"


def vectors_file(here, strategy="content_aware"):
    return here / "out" / "index" / f"vectors-{strategy}.pkl"


def load_index(here):
    return SearchIndex.load(index_file(here), file_sha256(chunks_file(here)))


def load_vectors(here, strategy="content_aware", sign=SIGN):
    return VectorIndex.load(vectors_file(here, strategy), file_sha256(chunks_file(here, strategy)), sign)


def search(capsys, yaml_file, *more):
    return run(capsys, "search", yaml_file, *more).out


# the loop of search: what the user types, one question per line
def ask(capsys, monkeypatch, yaml_file, typed, *more):
    monkeypatch.setattr("sys.stdin", io.StringIO(typed))
    return search(capsys, yaml_file, *more)


LINE = re.compile(r"(?:> )*\s*(\d+)\.\s+(-?\d+\.\d+)\s+(.+?)(?:\s+\[(.*)\])?")


# the printed results: (place, score, chunk id, what the brackets say or None)
def results(out):
    return [(int(m[1]), float(m[2]), m[3], m[4]) for m in map(LINE.fullmatch, out.splitlines()) if m]


# the results of the loop, one list per question: every question starts again from place 1
def answers(out):
    found = []
    for row in results(out):
        if row[0] == 1:
            found.append([])
        found[-1].append(row)
    return found
