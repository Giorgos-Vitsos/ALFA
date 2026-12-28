import csv
import json
import re
from dataclasses import asdict,replace
from pathlib import Path
from statistics import mean,median
import yaml
from rag_fs.config import Config,RetrievalConfig
from rag_fs.eval.label import check_queries,load_queries
from rag_fs.eval.relevance import relevant_chunks
from rag_fs.eval.rows import HIT_K,file_row,result_row,way_of
from rag_fs.index.greeklish import GreeklishLookup,drops,general_words,question_language
from rag_fs.index.tokenizer import STOP_WORDS,normalize
from rag_fs.models import Chunk,Document,Query,UserError
from rag_fs.retrieve.retriever import Retriever
from rag_fs.saved import load_documents

GREP_SMALL=STOP_WORDS|{
    "is","am","do","has","have","had","will","would","should","in","for","with","by","from","into","and","or","but",
    "not","if","as","than","then","there","where","whose","it","its","this","that","these","those","he","she","they",
    "we","us","our","their","his","her","any","some",
    "ποτε","ποσο","ποση","ποσα","ποσοι","ποσεσ","ποιον","ωσ","εχουν","εχουμε","ειχε","ειχαν",
    "pote","poso","posa","posoi"
}

def load_questions(config:Config,split:str)->tuple[list[Query],list[Document]]:
    path=Path(config.eval.queries)
    queries=load_queries(path)
    if not queries:
        raise UserError(f"no questions in {path}, write some with label")
    no_split=[query.qid for query in queries if not query.split]
    if no_split:
        raise UserError(f"{', '.join(no_split)} not in dev or test yet, run label with --split")
    docs=load_documents(config)
    problems=check_queries(queries,docs)
    if problems:
        raise UserError("the questions have problems:\n"+"\n".join(problems))
    queries=[query for query in queries if query.split==split]
    if not queries:
        raise UserError(f"no {split} questions in {path}")
    return queries,docs

def all_ways(modes,reranks,retrieval:RetrievalConfig,*parts)->list[tuple[str,Retriever]]:
    return [(mode,Retriever(replace(retrieval,rerank=rerank),*parts)) for mode in modes for rerank in reranks]#on/off

def right_chunks(queries:list[Query],chunks:list[Chunk],documents:list[Document])->dict[str,set[str]]:
    files={gold.file_path for query in queries for gold in query.gold}#answer files
    texts={doc.file_path:doc.raw_text for doc in documents if doc.file_path in files}
    by_file={}
    for chunk in chunks:
        if chunk.file_path not in files:
            continue
        if texts.get(chunk.file_path,"")[chunk.char_start:chunk.char_end]!=chunk.text:
            raise UserError(f"the chunks of {chunk.file_path} are from an older text, run chunk and index again")
        by_file.setdefault(chunk.file_path,[]).append(chunk)
    right={}
    for query in queries:
        near=[]
        for path in {gold.file_path for gold in query.gold}:#all files that are answer to that query
            near.extend(by_file.get(path,[]))
        right[query.qid]=relevant_chunks(near,query.gold)#we keep only the relevant
    lost=[qid for qid,ids in right.items() if not ids]#no id means no answer
    if lost:
        raise UserError(f"no chunk has the answer of {', '.join(lost)}")
    return right

def answer_files(queries:list[Query],documents:list[Document])->dict[str,dict]:
    from rag_fs.ingest.quality import quality_reasons

    by_path={doc.file_path:doc for doc in documents}
    about={}
    for query in queries:
        docs=[by_path[gold.file_path] for gold in query.gold]
        clean=any(not quality_reasons(doc) for doc in docs)
        types={doc.ext for doc in docs}
        about[query.qid]={"quality":"clean" if clean else "flagged","file_type":types.pop() if len(types)==1 else "mixed"}
    return about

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

def grep_words(question:str)->list[str]:
    words=re.findall(r"\w+(?:\S*\w)?",question.lower())
    lookup=GreeklishLookup({},near=False)
    general=general_words()
    greeklish=question_language(question,lookup,general)=="greeklish"
    out=[]
    for word in dict.fromkeys(words):
        norm=normalize(word)
        if norm not in GREP_SMALL and not drops(norm,lookup,None if greeklish else general):
            out.append(word)
    return out

def grep_rows(queries:list[Query],documents:list[Document])->list[dict]:
    words={query.qid:grep_words(query.text) for query in queries}#question and word to search
    every={word for asked in words.values() for word in asked}
    found={query.qid:[] for query in queries}
    for doc in documents:
        text=doc.raw_text.lower()
        counts={word:text.count(word) for word in every}
        for qid,asked in words.items():
            numbers=[counts[word] for word in asked if counts[word]]
            if numbers:
                found[qid].append((-len(numbers),-sum(numbers),doc.file_path))
    return [file_row(query,[path for _,_,path in sorted(found[query.qid])],"grep") for query in queries]

def average(rows:list[dict],column:str,middle=mean)->float|None:
    numbers=[row[column] for row in rows if row[column] is not None]
    return middle(numbers) if numbers else None

def summary(rows:list[dict])->list[dict]:
    groups={}
    for row in rows:
        groups.setdefault(way_of(row),[]).append(row)
    lines=[]
    for (mode,rerank),group in groups.items():
        lines.append({
            "mode":mode,
            "rerank":rerank,
            "questions":len(group),
            "recall":average(group,"recall"),
            "hit_1":average(group,"hit_1"),
            HIT_K:average(group,HIT_K),
            "mrr":average(group,"rr"),
            "mrr_found":average([row for row in group if row["recall"]],"rr"),
            "ndcg":average(group,"ndcg"),
            "file_hit_1":average(group,"file_hit_1"),
            f"file_{HIT_K}":average(group,f"file_{HIT_K}"),
            "file_mrr":average(group,"file_rr"),
            "ms":average(group,"ms_total",median),
        })
    return lines

def run_files(folder,name:str)->tuple[Path,Path,Path]:#decides the location
    return Path(folder)/f"{name}.csv",Path(folder)/f"{name}.yaml",Path(folder)/f"{name}.txt"

def save_run(rows:list[dict],config:Config,folder,name:str,notes:list[str])->Path:
    csv_path,yaml_path,_=run_files(folder,name)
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
