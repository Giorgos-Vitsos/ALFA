# reading made-up files with the real scanner and the real parsers
from pathlib import Path

from rag_fs.config import CorpusConfig, OCRConfig
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.parsers import parse_file
from rag_fs.ingest.pipeline import read_files

FIXTURES = Path(__file__).parent.parent / "fixtures"


# writes the files into a corpus folder and parses them
def parse_all(tmp_path, files):
    root = tmp_path / "corpus"
    root.mkdir()
    for name, data in files.items():
        (root / name).write_bytes(data)
    result = scan(CorpusConfig(roots=[root]))
    docs = {}
    for scanned in result.files:
        docs[scanned.rel_path.name] = parse_file(scanned)
    return docs


# same as parse_all for a single file
def parse_one(tmp_path, name, data):
    return parse_all(tmp_path, {name: data})[name]


# makes a test file outside the corpus and returns its bytes
def built(tmp_path, name, make):
    f = tmp_path / name
    make(f)
    return f.read_bytes()


# saves the picture as a file of the corpus and parses it
def parse_picture(tmp_path, name, image, ocr=None, **save):
    root = tmp_path / "corpus"
    root.mkdir()
    image.save(root / name, **save)
    scanned = scan(CorpusConfig(roots=[root])).files[0]
    return parse_file(scanned) if ocr is None else parse_file(scanned, ocr)


# the whole corpus: what the scanner finds, read
def read_all(corpus, ocr=OCRConfig(), **settings):
    return read_files(scan(corpus).files, corpus, ocr, **settings)
