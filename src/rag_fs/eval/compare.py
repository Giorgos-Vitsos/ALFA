from itertools import combinations
from rag_fs.eval.label import TYPES
from rag_fs.eval.rows import K
from rag_fs.eval.stats import bootstrap,differences,holm,interaction,mcnemar,wilcoxon_test
from rag_fs.config import Config

SEED=Config.seed
MIN_TOPICS=5
METRICS={
    "recall":("recall",mcnemar,False),
    "hit@1":("hit_1",mcnemar,False),
    f"hit@{K}":("hit_5",mcnemar,False),
    "mrr":("rr",wilcoxon_test,False),
    "mrr-found":("rr",wilcoxon_test,True),
    "ndcg":("ndcg",wilcoxon_test,False),
    "ms":("ms_total",None,False),
}
COLUMNS={"type":"evidence_type","language":"language","key-term":"key_term_loc"}

def ways(rows:list[dict],metric:str)->list[tuple]:
    found=list(dict.fromkeys((row["mode"],row["rerank"]) for row in rows))
    if metric=="recall":
        first=min(rerank for _,rerank in found)
        found=[way for way in found if way[1]==first]
    return found

def pairs(rows:list[dict],metric:str)->list[tuple]:
    wanted=[]
    for rerank in (0,1):#once with rerank and once without
        for a,b in (("hybrid","bm25"),("hybrid","dense"),("bm25","dense")):
            wanted.append(((a,rerank),(b,rerank)))
    for mode in ("bm25","dense","hybrid"):
        wanted.append(((mode,1),(mode,0)))
    found=ways(rows,metric)
    return [(a,b) for a,b in wanted if a in found and b in found]#only the ones we have data about

def split_by(rows:list[dict],column:str)->dict[str,list[dict]]:
    parts={}
    for row in rows:
        if row[column]:#throws empty
            parts.setdefault(row[column],[]).append(row)
    names=[kind for kind in TYPES if kind in parts]+sorted(name for name in parts if name not in TYPES)
    return {name:parts[name] for name in names}#dict

def values(rows:list[dict],metric:str,way:tuple)->dict[str,list]:
    column,_,found_only=METRICS[metric]
    by_topic={}
    for row in rows:
        if (row["mode"],row["rerank"])!=way or (found_only and not row["recall"]):
            continue
        by_topic.setdefault(row["topic_id"],[]).append(row[column])
    return by_topic

def means(parts:dict[str,list[dict]],metric:str)->list[dict]:
    lines=[]
    for group,rows in parts.items():
        for way in ways(rows,metric):
            by_topic=values(rows,metric,way)
            if len(by_topic)<MIN_TOPICS:
                continue
            mean,low,high=bootstrap(by_topic,SEED)
            questions=sum(len(numbers) for numbers in by_topic.values())
            lines.append({"way":way,"group":group,"questions":questions,"mean":mean,"low":low,"high":high})
    return lines

def compare(parts:dict[str,list[dict]],metric:str)->list[dict]:
    column,test,found_only=METRICS[metric]
    lines=[]
    for group,rows in parts.items():
        for a,b in pairs(rows,metric):
            by_topic=differences(rows,column,a,b,found_only)
            if len(by_topic)<MIN_TOPICS:
                continue
            diffs=[diff for numbers in by_topic.values() for diff in numbers]
            mean,low,high=bootstrap(by_topic,SEED)
            lines.append({"group":group,"a":a,"b":b,"questions":len(diffs),
                "higher":sum(diff>0 for diff in diffs),"lower":sum(diff<0 for diff in diffs),
                "mean":mean,"low":low,"high":high,"p":test(diffs) if test else None,"p_holm":None})
    if test:
        for line,p in zip(lines,holm([line["p"] for line in lines])):
            line["p_holm"]=p
    return lines

def between(parts:dict[str,list[dict]],metric:str)->list[dict]:
    column,_,found_only=METRICS[metric]
    lines=[]
    for (first,rows1),(second,rows2) in combinations(parts.items(),2):
        found=[]
        for way in ways(rows1,metric):#is it harder?
            found.append((way_name(way),values(rows1,metric,way),values(rows2,metric,way)))
        for a,b in pairs(rows1,metric):#is a better here?
            found.append((pair_name(a,b),differences(rows1,column,a,b,found_only),differences(rows2,column,a,b,found_only)))
        for what,topics1,topics2 in found:
            if len(topics1)<MIN_TOPICS or len(topics2)<MIN_TOPICS:
                continue
            mean,low,high=interaction(topics1,topics2,SEED)
            lines.append({"first":first,"second":second,"what":what,"mean":mean,"low":low,"high":high})
    return lines

def way_name(way:tuple)->str:
    return way[0]+("+rerank" if way[1] else "")

def pair_name(a:tuple,b:tuple)->str:
    return f"{way_name(a)} vs {way_name(b)}"

def show_number(number:float,metric:str,sign:bool=False)->str:
    digits=1 if metric=="ms" else 3
    number=round(number,digits)+0.0#+0 makes -0 go back to 0
    return f"{number:+.{digits}f}" if sign else f"{number:.{digits}f}"

def show_p(p:float)->str:
    return "<0.001" if p<0.001 else f"{p:.3f}"

def count(rows:list[dict],column:str)->int:
    return len({row[column] for row in rows})

def print_comparison(rows:list[dict],metric:str,column:str)->None:
    whole={"all":rows}
    parts=split_by(rows,column)
    print(f"{metric}, {count(rows,'qid')} questions, {count(rows,'topic_id')} topics")
    print("in brackets: the range where the number falls in 95% of the draws of other topics")
    print_means(means(whole|parts,metric),metric)
    small=[name for name,part in parts.items() if count(part,"topic_id")<MIN_TOPICS]
    if small:
        print(f"without {', '.join(small)}: fewer than {MIN_TOPICS} topics")
    if not pairs(rows,metric):
        print()
        print("nothing to compare: the file needs two ways that differ only in the mode or only in the reranker")
    else:
        print_pairs("all the questions",compare(whole,metric),metric)
        print_pairs("in each group",compare(parts,metric),metric)
    print_between(between(parts,metric),metric)

def print_means(lines:list[dict],metric:str)->None:
    print()
    if not lines:
        print(f"no averages: fewer than {MIN_TOPICS} topics")
        return
    groups=list(dict.fromkeys(line["group"] for line in lines))
    cells={(line["way"],line["group"]):line for line in lines}
    print(f"{'average':<16}"+"".join(f"{group:>24}" for group in groups))
    for way in dict.fromkeys(line["way"] for line in lines):
        texts=[]
        for group in groups:
            line=cells.get((way,group))
            texts.append("-" if line is None else f"{show_number(line['mean'],metric)} {show_range(line,metric)}")
        print(f"{way_name(way):<16}"+"".join(f"{text:>24}" for text in texts))

def show_range(line:dict,metric:str,sign:bool=False)->str:
    return f"({show_number(line['low'],metric,sign)} to {show_number(line['high'],metric,sign)})"

def print_pairs(title:str,lines:list[dict],metric:str)->None:
    if not lines:
        return
    tested=METRICS[metric][1] is not None
    print()
    print(f"{'first minus second, '+title:<44}{'difference':>30}{'higher':>9}{'lower':>7}{'same':>6}"+(f"{'p':>9}{'p holm':>9}" if tested else ""))
    for line in lines:
        name=pair_name(line["a"],line["b"])
        if line["group"]!="all":
            name=f"{line['group']}: {name}"
        same=line["questions"]-line["higher"]-line["lower"]
        numbers=f"{show_number(line['mean'],metric,True)} {show_range(line,metric,True)}"
        ps=f"{show_p(line['p']):>9}{show_p(line['p_holm']):>9}" if tested else ""
        print(f"{name:<44}{numbers:>30}{line['higher']:>9}{line['lower']:>7}{same:>6}{ps}")

def print_between(lines:list[dict],metric:str)->None:
    if not lines:
        return
    print()
    print(f"{'one group minus the other':<54}{'difference':>30}")
    for line in lines:
        name=f"{line['first']} - {line['second']}: {line['what']}"
        print(f"{name:<54}{show_number(line['mean'],metric,True)+' '+show_range(line,metric,True):>30}")
