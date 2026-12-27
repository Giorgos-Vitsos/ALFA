import math
from itertools import combinations
from pathlib import Path
from statistics import mean,median
from rag_fs.eval.rows import GROUPS,LOST,METRICS,STAGES,load_rows,lost_at,pair_name,way_name,way_of
from rag_fs.eval.stats import bootstrap,differences,holm,interaction,mcnemar,wilcoxon_test
from rag_fs.config import MODES,Config
from rag_fs.models import TYPES,UserError

SEED=Config.seed
MIN_TOPICS=5
BASE="base "
TESTS={"mcnemar":mcnemar,"wilcoxon":wilcoxon_test}

def load_results(path:Path)->list[dict]:
    if not path.is_file():
        raise UserError(f"no file {path}")
    needed={"qid","topic_id","mode","rerank",*GROUPS.values(),*(column for column,_,_ in METRICS.values())}
    try:
        rows=load_rows(path)
    except (ValueError,TypeError):#empty or failed to load
        rows=[]
    if not rows or not needed<=set(rows[0]):
        raise UserError(f"{path} is not a csv with results of alfa eval")
    return rows

def ways(rows:list[dict],metric:str)->list[tuple]:
    column=METRICS[metric][0]
    found=list(dict.fromkeys(way_of(row) for row in rows if row[column] is not None))
    if metric=="recall":
        first=min(rerank for _,rerank in found)
        found=[way for way in found if way[1]==first]
    return found

def pairs(rows:list[dict],metric:str)->list[tuple]:
    wanted=[]
    for rerank in (0,1):#once with rerank and once without
        for a,b in (("hybrid","bm25"),("hybrid","dense"),("bm25","dense")):
            wanted.append(((a,rerank),(b,rerank)))
    for mode in MODES:
        wanted.append(((mode,1),(mode,0)))
    for rerank in (0,1):
        for mode in MODES:
            wanted.append(((mode,rerank),("grep",0)))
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
        if way_of(row)!=way or (found_only and not row["recall"]):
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
            middle,low,high=bootstrap(by_topic,SEED)
            questions=sum(len(numbers) for numbers in by_topic.values())
            lines.append({"way":way,"group":group,"questions":questions,"mean":middle,"low":low,"high":high})
    return lines

def compare(parts:dict[str,list[dict]],metric:str,choose=pairs)->list[dict]:
    column,name,found_only=METRICS[metric]
    test=TESTS.get(name)
    lines=[]
    for group,rows in parts.items():
        for a,b in choose(rows,metric):
            by_topic=differences(rows,column,a,b,found_only)
            if len(by_topic)<MIN_TOPICS:
                continue
            diffs=[diff for numbers in by_topic.values() for diff in numbers]
            middle,low,high=bootstrap(by_topic,SEED)
            lines.append({"group":group,"a":a,"b":b,"questions":len(diffs),
                "higher":sum(diff>0 for diff in diffs),"lower":sum(diff<0 for diff in diffs),
                "mean":middle,"low":low,"high":high,"p":test(diffs) if test else None,"p_holm":None})
    if test:
        for line,p in zip(lines,holm([line["p"] for line in lines])):
            line["p_holm"]=p
    return lines

def between(parts:dict[str,list[dict]],metric:str,choose=pairs)->list[dict]:
    column,_,found_only=METRICS[metric]
    lines=[]
    for (first,rows1),(second,rows2) in combinations(parts.items(),2):
        found=[]
        for way in ways(rows1,metric):#is it harder?
            found.append((way_name(way),values(rows1,metric,way),values(rows2,metric,way)))
        for a,b in choose(rows1,metric):#is a better here?
            found.append((pair_name(a,b),differences(rows1,column,a,b,found_only),differences(rows2,column,a,b,found_only)))
        for what,topics1,topics2 in found:
            if len(topics1)<MIN_TOPICS or len(topics2)<MIN_TOPICS:
                continue
            middle,low,high=interaction(topics1,topics2,SEED)
            lines.append({"first":first,"second":second,"what":what,"mean":middle,"low":low,"high":high})
    return lines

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

def join_runs(rows_new:list[dict],rows_base:list[dict])->list[dict]:
    new=[row["qid"] for row in rows_new]
    base=[row["qid"] for row in rows_base]
    only_in_one=set(new)^set(base)
    if only_in_one:
        raise UserError(f"the two files dont have the same questions: {', '.join(sorted(only_in_one))}")
    new_way=set(way_of(row) for row in rows_new)
    base_way=set(way_of(row) for row in rows_base)
    both_way=new_way&base_way
    if not both_way:
        raise UserError("the two files dont have a single way of searching in common")
    combined=[]
    for row in rows_new:
        if way_of(row) in both_way:
            combined.append(row)
    for row in rows_base:
        if way_of(row) in both_way:
            temp=dict(row)#so the original dont change
            temp["mode"]=BASE+temp["mode"]
            combined.append(temp)
    return combined

def pair_to_base(rows:list[dict],metric:str)->list[tuple]:
    wanted=[]
    for mode,rerank in ways(rows,metric):
        if mode in MODES:
            wanted.append(((mode,rerank),(BASE+mode,rerank)))
    return wanted

def failures(parts:dict[str,list[dict]])->list[dict]:
    lines=[]
    for group,rows in parts.items():
        for way in ways(rows,"mrr"):
            lost={place:[] for place in LOST}#makes a dict with an empty list to fill for each
            questions=0#to know which question is it
            for row in rows:
                if way_of(row)!=way:
                    continue
                questions+=1
                place=lost_at(row)
                if place is not None:#none means didnt get lost
                    lost[place].append(row["qid"])
            lines.append({"group":group,"way":way,"questions":questions,"lost":lost})
    return lines

def times(rows:list[dict])->list[dict]:
    lines=[]
    for way in ways(rows,"ms"):
        for stage in STAGES:
            numbers=[]
            for row in rows:
                ms=row[f"ms_{stage}"]
                if way_of(row)==way and ms is not None:#none means it didnt run
                    numbers.append(ms)
            if not numbers:
                continue
            numbers.sort()
            p95=math.ceil(len(numbers)*95/100)
            lines.append({"way":way,"stage":stage,"questions":len(numbers),"median":median(numbers),"p95":numbers[p95-1]})
    return lines
