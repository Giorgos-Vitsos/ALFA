# four small files and three questions about them, for the commands eval and tune
import csv
from pathlib import Path

from rag_fs.models import Chunk, Document, GoldSpan, Query, save_jsonl


TEXTS = {"home/lease.txt": "The rent of the flat is 450 euro every month.",
         "home/cat.txt": "The cat is called Moka and eats twice a day.",
         "σχολή/ασκηση.txt": "Η προθεσμία της άσκησης είναι στις 20 Μαΐου.",
         "old/bills.txt": "The electricity of the flat was 80 euro in March."}
WAYS = [("bm25", "0"), ("bm25", "1"), ("dense", "0"), ("dense", "1"), ("hybrid", "0"), ("hybrid", "1")]

GREP = ("grep", "0")  # it runs last, when no --mode was asked


def doc(path, text):
    return Document(Path(path), "root_0", ".txt", text, 0.0, "prose", "ok", f"sha of {path}")


def whole(path, text):
    return Chunk(f"{path}#0-{len(text)}", Path(path), 0, len(text), text, text, "prose", "content_aware")


def query(qid, text, path, answer, split, kind="prose", **more):
    start = TEXTS[path].index(answer)
    gold = [GoldSpan(Path(path), start, start + len(answer), answer, f"sha of {path}")]
    return Query(qid, "t" + qid[1:], kind, split, text, gold, "me", language="en", **more)


QUERIES = [query("q001", "how much is the rent of the flat", "home/lease.txt", "450 euro", "dev"),
           query("q002", "Moka", "home/cat.txt", "Moka", "dev", "lexical", key_term="Moka", key_term_loc="content"),
           query("q003", "προθεσμία άσκησης", "σχολή/ασκηση.txt", "20 Μαΐου", "test")]
BM25 = ("--mode", "bm25", "--no-rerank")


# the only csv of the results with this name (* is any letters)
def rows(here, name="*"):
    file, = (here / "out" / "results").glob(f"{name}.csv")
    with open(file, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def nothing_saved(here):
    return not (here / "out" / "results").exists()


# the documents and the questions, and the lines of the yaml that say where they are
def add_questions(here, yaml_file, queries):
    text = yaml_file.read_text(encoding="utf-8")
    yaml_file.write_text(text.replace("ingest:\n", "ingest:\n  documents: documents.jsonl\n")
                         + "eval:\n  queries: questions.jsonl\n  results: out/results\n", encoding="utf-8")
    save_jsonl([doc(*item) for item in TEXTS.items()], here / "documents.jsonl")
    save_jsonl(queries, here / "questions.jsonl")
