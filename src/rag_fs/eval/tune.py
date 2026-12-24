from dataclasses import replace
from statistics import mean
from rag_fs.config import Config
from rag_fs.eval.compare import MIN_TOPICS,SEED,show_number,show_range,way_name
from rag_fs.eval.rows import K
from rag_fs.eval.run import evaluate,right_chunks
from rag_fs.eval.stats import bootstrap
from rag_fs.index.store import SearchIndex
from rag_fs.index.vector_cache import embed_all
from rag_fs.index.vectors import VectorIndex
from rag_fs.ingest.chunker import chunk_doc
from rag_fs.models import Document,Query
from rag_fs.retrieve.retriever import Retriever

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
            raise ValueError(f"overlap should be from 0 up to 1 (without 1), not {value}")
        return
    least=K if name=="pool_size" else 1
    if value<least:
        raise ValueError(f"{name} should be at least {least}, not {value}")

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
        searches=[]
        for mode in modes:
            for rerank in reranks:#on/off
                retrieval=replace(config.retrieval,rerank=rerank,top_k=K,pool_size=max(config.retrieval.pool_size,K))
                searches.append((mode,Retriever(retrieval,index,vectors,embedder,reranker,texts)))
        for row in evaluate(queries,right,searches,config.chunking.strategy):
            rows.append({"setting":name,"chunk_chars":round(length),**row})
        if progress is not None:
            progress(done,len(found))
    return rows

def by_setting(rows:list[dict])->dict[str,list[dict]]:
    parts={}
    for row in rows:
        parts.setdefault(row["setting"],[]).append(row)
    return parts

def question_scores(rows:list[dict])->dict[tuple[str,str],float]:
    found={}
    for row in rows:
        found.setdefault((row["topic_id"],row["qid"]),[]).append(row["rr"])
    return {key:mean(numbers) for key,numbers in found.items()}

def change(rows:list[dict],base:list[dict])->dict|None:
    before=question_scores(base)
    by_topic={}
    for (topic,qid),score in question_scores(rows).items():
        by_topic.setdefault(topic,[]).append(score-before[topic,qid])
    if len(by_topic)<MIN_TOPICS:
        return None
    middle,low,high=bootstrap(by_topic,SEED)
    return {"mean":middle,"low":low,"high":high}

def print_tuning(rows:list[dict])->None:
    parts=by_setting(rows)
    base=parts["yaml"]
    ways=list(dict.fromkeys((row["mode"],row["rerank"]) for row in rows))
    print(f"mrr@{K} on dev, {len({row['qid'] for row in rows})} questions")
    print(f"{'setting':<22}{'chars':>7}"+"".join(f"{way_name(way):>15}" for way in ways)+f"{'average':>10}{'minus the yaml':>28}")
    for name,part in parts.items():
        line=f"{name:<22}{part[0]['chunk_chars']:>7}"
        for way in ways:
            line+=f"{mean(row['rr'] for row in part if (row['mode'],row['rerank'])==way):>15.3f}"
        line+=f"{mean(row['rr'] for row in part):>10.3f}"
        diff=change(part,base) if name!="yaml" else None
        line+=f"{'-' if diff is None else show_number(diff['mean'],'mrr',True)+' '+show_range(diff,'mrr',True):>28}"
        print(line)
    print("chars: the average length of a chunk. Longer chunks hold an answer more easily, so they gain a little without a better search")
    print("in brackets: the range where the difference falls in 95% of the draws of other topics. If it has 0 inside, keep the yaml")
