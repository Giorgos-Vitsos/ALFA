from dataclasses import replace
from statistics import mean
from rag_fs.config import Config
from rag_fs.eval.rows import K
from rag_fs.eval.run import all_ways,evaluate,right_chunks
from rag_fs.index.store import SearchIndex
from rag_fs.index.vector_cache import embed_all
from rag_fs.index.vectors import VectorIndex
from rag_fs.ingest.chunker import chunk_doc
from rag_fs.models import Document,Query,UserError

SETTINGS={
    "pool_size":"retrieval",
    "rrf_k":"retrieval",
    "narrative_words":"chunking",
    "overlap":"chunking",
    "tabular_rows":"chunking"
}

def check_value(name:str,value)->None:
    if name=="overlap":
        if not 0<=value<1:
            raise UserError(f"overlap should be from 0 up to 1 (without 1), not {value}")
        return
    least=K if name=="pool_size" else 1
    if value<least:
        raise UserError(f"{name} should be at least {least}, not {value}")

def variants(config:Config,tries:dict)->list[tuple[str,Config]]:
    out=[("yaml",config)]
    for setting in SETTINGS:
        section=SETTINGS[setting]
        part=getattr(config,section)
        values=tries.get(setting) or []#if it was not given
        for value in dict.fromkeys(values):#each value once
            check_value(setting,value)
            if value==getattr(part,setting):#same as the yaml
                continue
            new_part=replace(part,**{setting:value})
            new_config=replace(config,**{section:new_part})
            out.append((f"{setting}={value}",new_config))
    return out

def build(config:Config,docs:list[Document],embedder,cache,embedding=None):
    chunks=[chunk for doc in docs for chunk in chunk_doc(doc,config.chunking)]
    index=SearchIndex.build(chunks,workers=config.ingest.workers)
    vectors=None
    if embedder is not None:
        vectors=VectorIndex.build(chunks,embed_all(embedder,cache,[chunk.index_text for chunk in chunks],progress=embedding))
    return chunks,index,vectors

def tune(found:list[tuple[str,Config]],queries:list[Query],docs:list[Document],modes,reranks,embedder=None,reranker=None,cache=None,progress=None,embedding=None)->list[dict]:
    rows=[]
    built=None#settings of what we have in memory
    chunks,index,vectors,right,texts,length=[],None,None,{},{},0
    for done,(name,config) in enumerate(found,start=1):
        if config.chunking!=built:#if we need new chunks
            chunks,index,vectors=build(config,docs,embedder,cache,embedding)
            right=right_chunks(queries,chunks,docs)
            texts={chunk.chunk_id:chunk.index_text for chunk in chunks}
            length=mean(len(chunk.text) for chunk in chunks)
            built=config.chunking
        assert index is not None#for pyright
        retrieval=replace(config.retrieval,top_k=K,pool_size=max(config.retrieval.pool_size,K))
        searches=all_ways(modes,reranks,retrieval,index,vectors,embedder,reranker,texts)
        for row in evaluate(queries,right,searches,config.chunking.strategy):
            rows.append({"setting":name,"chunk_chars":round(length),**row})
        if progress is not None:
            progress(done,len(found))
    return rows
