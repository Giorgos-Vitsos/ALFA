from rag_fs.eval.metrics import hit,ndcg,reciprocal_rank
from rag_fs.models import Query,RetrievalResult

K=5#how many resuts the metric counts
STAGES=("bm25","embed_query","dense","fusion","rerank","total")#timed parts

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
        "qid":query.qid,
        "topic_id":query.topic_id,
        "split":query.split,
        "evidence_type":query.evidence_type,
        "language":query.language,
        "key_term_loc":query.key_term_loc,
        "chunk_strategy":chunk_strategy,
        "mode":result.mode,
        "rerank":int("rerank" in result.timings),
        "recall":int(hit(pool,relevant,len(pool))),
        "hit_1":int(hit(final,relevant,1)),
        "hit_5":int(hit(final,relevant,K)),
        "rr":reciprocal_rank(final,relevant,K),
        "ndcg":ndcg(final,relevant,K),
        "pool_rank":first_rank(pool,relevant),
        "final_rank":first_rank(final,relevant),
    }
    for stage in STAGES:
        row[f"ms_{stage}"]=result.timings.get(stage)
    return row
