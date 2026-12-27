# rows as alfa eval writes them, without a search: what compare and the tables read


BM25, DENSE, HYBRID = ("bm25", 0), ("dense", 0), ("hybrid", 0)
BM25_R, DENSE_R, HYBRID_R = ("bm25", 1), ("dense", 1), ("hybrid", 1)
ALL = [BM25, BM25_R, DENSE, DENSE_R, HYBRID, HYBRID_R]


def row(qid, way, rr=0.0, topic=None, kind="prose", recall=1, **more):
    return {"qid": qid, "topic_id": topic or "t" + qid, "evidence_type": kind, "language": "en", "key_term_loc": "",
            "quality": "clean", "file_type": ".pdf",
            "mode": way[0], "rerank": float(way[1]), "recall": recall, "rr": rr, "hit_1": float(rr == 1), "hit_5": float(rr > 0),
            "ndcg": rr, "pool_rank": 1.0 if recall else None, "ms_total": 10.0} | more


# one topic for each number of a, b has the other numbers
def two_ways(first, second, a=HYBRID, b=BM25, kind="prose", start=0, **more):
    rows = []
    for i, (x, y) in enumerate(zip(first, second, strict=True), start=start):
        rows += [row(f"{i:03}", b, y, kind=kind, **more), row(f"{i:03}", a, x, kind=kind, **more)]
    return rows
