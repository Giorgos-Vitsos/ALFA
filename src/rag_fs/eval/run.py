import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean,median
import yaml
from rag_fs.config import Config
from rag_fs.eval.label import TYPES
from rag_fs.eval.relevance import relevant_chunks
from rag_fs.eval.rows import K,result_row
from rag_fs.models import Chunk,Document,Query

def right_chunks(queries:list[Query],chunks:list[Chunk],documents:list[Document])->dict[str,set[str]]:
    files={gold.file_path for query in queries for gold in query.gold}#answer files
    texts={doc.file_path:doc.raw_text for doc in documents if doc.file_path in files}
    by_file={}
    for chunk in chunks:
        if chunk.file_path not in files:
            continue
        if texts.get(chunk.file_path,"")[chunk.char_start:chunk.char_end]!=chunk.text:
            raise ValueError(f"the chunks of {chunk.file_path} are from an older text, run chunk and index again")
        by_file.setdefault(chunk.file_path,[]).append(chunk)
    right={}
    for query in queries:
        near=[]
        for path in {gold.file_path for gold in query.gold}:#all files that are answer to that query
            near.extend(by_file.get(path,[]))
        right[query.qid]=relevant_chunks(near,query.gold)#we keep only the relevant
    lost=[qid for qid,ids in right.items() if not ids]#no id means no answer
    if lost:
        raise ValueError(f"no chunk has the answer of {', '.join(lost)}")
    return right

def evaluate(queries:list[Query],right:dict[str,set[str]],searches:list,chunk_strategy:str,progress=None)->list[dict]:#searches: (mode,retriever)
    for mode,retriever in searches:
        retriever.search(queries[0].text,mode)#we throw those searches is just to activate each once
    rows=[]
    for done,query in enumerate(queries,start=1):
        for mode,retriever in searches:
            result=retriever.search(query.text,mode)
            rows.append(result_row(query,right[query.qid],result,chunk_strategy))
        if progress is not None:#calls the progress function
            progress(done,len(queries))
    return rows

def summary(rows:list[dict])->list[dict]:
    groups={}
    for row in rows:
        groups.setdefault((row["mode"],row["rerank"]),[]).append(row)
    lines=[]
    for (mode,rerank),group in groups.items():
        found=[row["rr"] for row in group if row["recall"]]
        lines.append({
            "mode":mode,
            "rerank":rerank,
            "questions":len(group),
            "recall":mean(row["recall"] for row in group),
            "hit_1":mean(row["hit_1"] for row in group),
            "hit_5":mean(row["hit_5"] for row in group),
            "mrr":mean(row["rr"] for row in group),
            "mrr_found":mean(found) if found else None,
            "ndcg":mean(row["ndcg"] for row in group),
            "ms":median(row["ms_total"] for row in group),
        })
    return lines

def print_summary(rows:list[dict],pool_size:int)->None:
    print_table("all",rows,pool_size)
    for kind in TYPES:
        part=[row for row in rows if row["evidence_type"]==kind]
        if part:
            print_table(kind,part,pool_size)

def print_table(title:str,rows:list[dict],pool_size:int)->None:
    count=len({row["qid"] for row in rows})
    print()
    print(f"{title}, {count} question{'' if count==1 else 's'}")
    names=[f"recall@{pool_size}","hit@1",f"hit@{K}",f"mrr@{K}","mrr if found",f"ndcg@{K}","ms"]
    print(f"{'':<16}"+"".join(f"{name:>14}" for name in names))
    for line in summary(rows):
        way=line["mode"]+(" + rerank" if line["rerank"] else "")
        numbers=[]
        for key in ("recall","hit_1","hit_5","mrr","mrr_found","ndcg"):
            numbers.append("-" if line[key] is None else f"{line[key]:.3f}")
        numbers.append(f"{line['ms']:.1f}")
        print(f"{way:<16}"+"".join(f"{number:>14}" for number in numbers))

def run_files(folder,name:str)->tuple[Path,Path]:#decides the location
    return Path(folder)/f"{name}.csv",Path(folder)/f"{name}.yaml"

def save_run(rows:list[dict],config:Config,folder,name:str,notes:list[str])->Path:
    csv_path,yaml_path=run_files(folder,name)
    csv_path.parent.mkdir(parents=True,exist_ok=True)
    settings=json.loads(json.dumps(asdict(config),default=str))#everything becomes correct type
    with open(yaml_path,"x",encoding="utf-8") as f:#x for no overwrite
        for note in notes:
            f.write(f"# {' '.join(note.split())}\n")
        yaml.safe_dump(settings,f,allow_unicode=True,sort_keys=False)
    with open(csv_path,"x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path
