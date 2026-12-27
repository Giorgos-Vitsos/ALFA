from dataclasses import replace
from pathlib import Path
from rag_fs.config import Config
from rag_fs.index.store import SearchIndex
from rag_fs.ingest.file_scanner import file_sha256
from rag_fs.models import Chunk,Document,UserError,load_jsonl
from rag_fs.retrieve.retriever import Retriever

def chunks_path(config:Config)->Path:#each strategy has its own files
    return Path(config.chunking.chunks_dir)/f"chunks-{config.chunking.strategy}.jsonl"

def index_path(config:Config)->Path:
    return Path(config.index.folder)/f"index-{config.chunking.strategy}.pkl"

def vectors_path(config:Config)->Path:
    return Path(config.index.folder)/f"vectors-{config.chunking.strategy}.pkl"#different path for each strategy

def load_documents(config:Config)->list[Document]:
    path=Path(config.ingest.documents)
    if not path.is_file():
        raise UserError("no parsed text, run ingest first")
    return load_jsonl(Document,path)

def check_chunks(config:Config)->Path:
    path=chunks_path(config)
    if not path.is_file():
        raise UserError("no chunks, run chunk first")
    return path

def load_chunks(config:Config)->list[Chunk]:
    return load_jsonl(Chunk,check_chunks(config))

def log_question(question:str,path:str)->None:
    if not path:#no log
        return
    out=Path(path).expanduser()
    out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,"a",encoding="utf-8") as f:
        f.write(question+"\n")

def load_search(config:Config,top_k:int,mode:str|None=None,rerank:bool|None=None,need_chunks:bool=True)->tuple[Retriever,str,dict[str,Chunk]]:
    if mode is None:#without the flag the yaml decides
        mode=config.retrieval.retriever
    if rerank is None:
        rerank=config.retrieval.rerank
    chunks_file=check_chunks(config)
    if mode!="bm25" and not vectors_path(config).is_file():#cant find vectors so we error before loading to save time
        raise UserError(f"file {vectors_path(config)} cannot be found, try run embed first")
    source=file_sha256(chunks_file)
    index=SearchIndex.load(index_path(config),source)
    vectors,embedder=None,None#bm25 dont need them
    if mode!="bm25":
        vectors,embedder=load_dense(config,source)#load only if needed
    retrieval=replace(config.retrieval,pool_size=max(config.retrieval.pool_size,top_k),top_k=top_k,rerank=rerank)
    reranker=load_reranker(config) if rerank else None
    chunks={}
    if need_chunks or rerank:#rerank needs the texts
        chunks={chunk.chunk_id:chunk for chunk in load_jsonl(Chunk,chunks_file)}
    texts={chunk_id:chunk.index_text for chunk_id,chunk in chunks.items()}#we make a dict with the text related to the chunk
    return Retriever(retrieval,index,vectors,embedder,reranker,texts),mode,chunks

def load_dense(config:Config,source:str):#loads vectors and models
    from rag_fs.index.embedder import Embedder
    from rag_fs.index.vector_cache import signature
    from rag_fs.index.vectors import VectorIndex

    embedder=Embedder(config.models)#loads the dense model
    return VectorIndex.load(vectors_path(config),source,signature(embedder.profile)),embedder#loads the vectors

def load_reranker(config:Config):
    from rag_fs.index.embedder import ModelNotDownloaded
    from rag_fs.retrieve.rerank import Reranker

    try:
        return Reranker(config.models)
    except ModelNotDownloaded as e:
        raise UserError(f"{e}. No reranker model was found, download it or use --no-rerank to disable it") from e

def sizes(config:Config)->dict[str,int|None]:
    paths={
        "documents":Path(config.ingest.documents),
        "chunks":chunks_path(config),
        "index":index_path(config),
        "vectors":vectors_path(config),
        "ingest cache":Path(config.ingest.cache),
        "vector cache":Path(config.index.vector_cache)
    }
    found={}
    for name,path in paths.items():
        found[name]=path.stat().st_size if path.is_file() else None
    return found
