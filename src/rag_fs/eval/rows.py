import csv
from pathlib import Path
from rag_fs.eval.metrics import hit,ndcg,reciprocal_rank
from rag_fs.models import Query,RetrievalResult

K=5#how many resuts the metric counts
HIT_K=f"hit_{K}"
STAGES=("bm25","embed_query","dense","fusion","rerank","total")#timed parts
QUERY_COLUMNS=("qid","topic_id","split","evidence_type","language","key_term_loc")
FILE_COLUMNS=("quality","file_type")
TEXT_COLUMNS=QUERY_COLUMNS+FILE_COLUMNS+("chunk_strategy","mode")
METRICS={
    "recall":("recall","mcnemar",False),
    "hit@1":("hit_1","mcnemar",False),
    f"hit@{K}":(HIT_K,"mcnemar",False),
    "mrr":("rr","wilcoxon",False),
    "mrr-found":("rr","wilcoxon",True),
    "ndcg":("ndcg","wilcoxon",False),
    "ms":("ms_total",None,False),
}
GROUPS={"type":"evidence_type","language":"language","key-term":"key_term_loc","quality":"quality","file-type":"file_type"}
LOST=("not found","found low","lost by rerank")

def first_rank(found:list[str],relevant:set[str])->int|None:
    for i,id in enumerate(found,start=1):
        if id in relevant:
            return i
    return None

def result_row(query:Query,relevant:set[str],result:RetrievalResult,chunk_strategy:str)->dict:#one line of the csv
    if not relevant:
        raise ValueError(f"{query.qid} has no right chunk")
    pool=[found.chunk_id for found in result.pool]
    final=[found.chunk_id for found in result.final]
    row={
        **{name:getattr(query,name) for name in QUERY_COLUMNS},
        "chunk_strategy":chunk_strategy,
        "mode":result.mode,
        "rerank":int("rerank" in result.timings),
        "recall":int(hit(pool,relevant,len(pool))),
        "hit_1":int(hit(final,relevant,1)),
        HIT_K:int(hit(final,relevant,K)),
        "rr":reciprocal_rank(final,relevant,K),
        "ndcg":ndcg(final,relevant,K),
        "pool_rank":first_rank(pool,relevant),
        "final_rank":first_rank(final,relevant),
    }
    for stage in STAGES:
        row[f"ms_{stage}"]=result.timings.get(stage)
    return row

def lost_at(row:dict)->str|None:
    if row[HIT_K]:
        return None
    if row["pool_rank"] is None:
        return "not found"
    if row["pool_rank"]<=K:
        return "lost by rerank"
    return "found low"

def load_rows(path:Path)->list[dict]:
    out=[]
    with open(path,encoding="utf-8",newline="") as f:
        readings=csv.DictReader(f)
        for line in readings:
            row={}
            for name,value in line.items():
                if name in TEXT_COLUMNS:
                    row[name]=value
                else:
                    if value=="":#empty never takes 0
                        row[name]=None
                    else:
                        row[name]=float(value)
            out.append(row)
    return out

def way_of(row:dict)->tuple:
    return row["mode"],row["rerank"]

def way_name(way:tuple,plus:str="+")->str:
    return way[0]+(f"{plus}rerank" if way[1] else "")

def pair_name(a:tuple,b:tuple)->str:
    return f"{way_name(a)} vs {way_name(b)}"
