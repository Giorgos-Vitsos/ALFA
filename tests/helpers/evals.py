# rows as alfa eval writes them, without a search: what compare and the tables read
from rag_fs.eval.rows import STAGES

BM25, DENSE, HYBRID = ("bm25", 0), ("dense", 0), ("hybrid", 0)
BM25_R, DENSE_R, HYBRID_R = ("bm25", 1), ("dense", 1), ("hybrid", 1)
ALL = [BM25, BM25_R, DENSE, DENSE_R, HYBRID, HYBRID_R]
GREP = ("grep", 0)
NO_CHUNKS = dict.fromkeys(["recall", "rr", "hit_1", "hit_5", "ndcg", "pool_rank", "ms_total"])


def row(qid, way, rr=0.0, topic=None, kind="prose", recall=1, **more):
    return {"qid": qid, "topic_id": topic or "t" + qid, "evidence_type": kind, "language": "en", "key_term_loc": "",
            "quality": "clean", "file_type": ".pdf",
            "mode": way[0], "rerank": float(way[1]), "recall": recall, "rr": rr, "hit_1": float(rr == 1), "hit_5": float(rr > 0),
            "ndcg": rr, "pool_rank": 1.0 if recall else None, "ms_total": 10.0,
            "file_rr": rr, "file_hit_1": float(rr == 1), "file_hit_5": float(rr > 0)} | more


# the time of every stage in ms, the ones that did not run are empty: timed("1", BM25, bm25=2.0, total=3.0)
def timed(qid, way, **ms):
    return row(qid, way) | {f"ms_{stage}": ms.get(stage) for stage in STAGES}


# grep finds files and not chunks
def grep_row(qid, rr=0.0, **more):
    return row(qid, GREP, rr, **more) | NO_CHUNKS


# one topic for each number of a, b has the other numbers
def two_ways(first, second, a=HYBRID, b=BM25, kind="prose", start=0, **more):
    rows = []
    for i, (x, y) in enumerate(zip(first, second, strict=True), start=start):
        rows += [row(f"{i:03}", b, y, kind=kind, **more), row(f"{i:03}", a, x, kind=kind, **more)]
    return rows
