from pathlib import Path
import csv
import numpy as np
from scipy.stats import binomtest,wilcoxon

ROUNDS=10000#number of lot

def load_rows(path:Path):
    out=[]
    with open(path,encoding="utf-8",newline="") as f:
        readings=csv.DictReader(f)
        for line in readings:
            row={}
            for name,value in line.items():
                if name in ["qid","topic_id","split","evidence_type","language","key_term_loc","chunk_strategy","mode"]:
                    row[name]=value
                else:
                    if value=="":#empty never takes 0
                        row[name]=None
                    else:
                        row[name]=float(value)
            out.append(row)
    return out

def differences(rows,metric,a,b,found_only=False):
    first={}
    second={}
    for row in rows:
        way=(row["mode"],row["rerank"])
        if way==a:
            first[row["qid"]]=row
        if way==b:
            second[row["qid"]]=row
    if not first or not second:
        raise ValueError(f"no results for {a} or {b}")
    alone=set(first)^set(second)#only in 1
    if alone:
        raise ValueError(f"questions with only one of the two ways: {', '.join(sorted(alone))}")
    by_topic={}
    for qid,row in first.items():
        other=second[qid]
        if found_only and not (row["recall"] and other["recall"]):
            continue
        by_topic.setdefault(row["topic_id"],[]).append(row[metric]-other[metric])
    return by_topic

def mcnemar(diffs):
    wins=sum(d>0 for d in diffs)
    losses=sum(d<0 for d in diffs)
    if wins+losses==0:
        return 1.0
    return float(binomtest(wins,wins+losses).pvalue)#probability of wins on so many trials (wins+losses)

def wilcoxon_test(diffs):
    diffs=np.round(diffs,9)
    if not diffs.any():
        return 1.0
    return float(wilcoxon(diffs).pvalue)#pyright: ignore[reportAttributeAccessIssue]

def middle95(values):
    low,high=np.percentile(values,[2.5,97.5])
    return float(low),float(high)

def bootstrap(by_topic,seed):
    sums=np.array([sum(diffs) for diffs in by_topic.values()])
    counts=np.array([len(diffs) for diffs in by_topic.values()])
    n=len(sums)#number of topics
    picks=np.random.default_rng(seed).integers(0,n,size=(ROUNDS,n))
    means=sums[picks].sum(axis=1)/counts[picks].sum(axis=1)
    low,high=middle95(means)
    return float(sums.sum()/counts.sum()),low,high

def interaction(first,second,seed):
    topics=sorted(set(first)|set(second))
    sums1=np.array([sum(first.get(t,[])) for t in topics])
    counts1=np.array([len(first.get(t,[])) for t in topics])
    sums2=np.array([sum(second.get(t,[])) for t in topics])
    counts2=np.array([len(second.get(t,[])) for t in topics])
    n=len(topics)
    picks=np.random.default_rng(seed).integers(0,n,size=(ROUNDS,n))#the same topics for both
    drawn1=counts1[picks].sum(axis=1)
    drawn2=counts2[picks].sum(axis=1)
    keep=(drawn1>0)&(drawn2>0)
    means1=sums1[picks].sum(axis=1)[keep]/drawn1[keep]
    means2=sums2[picks].sum(axis=1)[keep]/drawn2[keep]
    low,high=middle95(means1-means2)
    return float(sums1.sum()/counts1.sum()-sums2.sum()/counts2.sum()),low,high

def holm(ps):#adjusts p based on number of tries
    order=sorted(range(len(ps)),key=lambda i:ps[i])
    fixed=[0.0]*len(ps)
    biggest=0.0
    for place,i in enumerate(order):
        p=min(1.0,ps[i]*(len(ps)-place))#chance cant be over 1
        biggest=max(biggest,p)
        fixed[i]=biggest
    return fixed
