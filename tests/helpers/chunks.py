# a document and a chunk made by hand, without reading a file
from pathlib import Path

from rag_fs.config import ChunkingConfig
from rag_fs.ingest.chunker import chunk_doc
from rag_fs.models import Chunk, Document


def document(text, path="notes/os.md", content_type="prose", status="ok"):
    return Document(file_path=Path(path), root_id="root_0", ext=Path(path).suffix, raw_text=text,
                    last_modified=0.0, content_type=content_type, parse_status=status, sha256="0" * 64)


# index_text is what the indexes read; without it, the text itself
def chunk(chunk_id, text="text", path="notes.txt", index_text=None):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=len(text), text=text,
                 index_text=text if index_text is None else index_text, content_type="narrative",
                 chunk_strategy="content_aware")


# as the chunker gives it: the file first, then the text (D32: a file without text is found by its name)
def file_chunk(chunk_id, text, path="notes.txt"):
    return chunk(chunk_id, text, path, index_text=f"File: {path}\n\n{text}")


def chunks_of(doc, words=400, overlap=0.2):
    return chunk_doc(doc, ChunkingConfig(narrative_words=words, overlap=overlap))


# a table of 300 rows, short and long ones
TABLE = "\n".join(f"Όνομα: φοιτητής{i}; Βαθμός: {i % 10}" + "; Σχόλιο: πολύ καλή δουλειά" * (i % 7)
                  + ("\n" if i % 11 == 0 else "") for i in range(300))


# 80 small functions, with empty lines inside them and a few long comments
FUNCTIONS = "\n".join(
    f"def f{i}(x):\n" + "\n".join(f"    y{j} = x + {j}" + ("\n" if j % 4 == 3 else "") for j in range(i % 9 + 1))
    + ("\n\n" + "    # " + "λέξη " * 30 if i % 13 == 0 else "") + "\n"
    for i in range(80))


def numbered(count):
    return " ".join(f"w{i}" for i in range(count))


# a text with every kind of thing that a section can have, and a long text of words
FENCE = "```"
LONG = ("Εισαγωγικό κείμενο.\n\n# Κεφάλαιο 1\n\nΠρώτη παράγραφος.\n\n## 1.1\n\n" + "λέξη " * 300
        + f"\n\n{FENCE}\n# σχόλιο\n{FENCE}\n\n#: 1; Όνομα: Μαρία\n\n### 1.1.1\n\nτέλος  \n\n\n# Κεφάλαιο 2\n")
MIXED = " ".join(f"λέξη{i}," + ("\n\n" if i % 37 == 0 else "") for i in range(1000))
