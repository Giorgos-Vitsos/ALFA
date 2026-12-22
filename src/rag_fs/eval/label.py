import hashlib
import random
import re
from collections.abc import Iterable
from rag_fs.index.tokenizer import normalize
from dataclasses import dataclass
from rag_fs.models import Document,GoldSpan,Query,load_jsonl,save_jsonl
from rag_fs.generate.context import widen_start,widen_end
from pathlib import Path

TYPES=("prose","lexical","structured","standalone")
EMPTY_FILE=hashlib.sha256(b"").hexdigest()#sha256 of 0 bytes

@dataclass
class Match:
    document:Document
    start:int
    end:int

def fold(text:str)->str:
    translation_table={}
    for char in set(text):
        new_char=normalize(char)
        if len(new_char)==1:
            translation_table[ord(char)]=new_char
    out=text.translate(translation_table)
    return out

def find_text(folded:str,words:str)->list[tuple[int,int]]:
    parts=fold(words).split()
    if not parts:#nothing to search
        return []
    escaped=[re.escape(part) for part in parts]#it fixes special char
    pattern=r"\s+".join(escaped)#with white space or cut
    return [match.span() for match in re.finditer(pattern,folded)]

def search_documents(documents:Iterable[Document],folded,words:str,per_file:int=3):
    seen=set()
    for doc,text in zip(documents,folded):
        if doc.sha256 in seen:
            continue
        seen.add(doc.sha256)
        found=find_text(text,words)
        for match in found[:per_file]:
            yield Match(doc,match[0],match[1])

def search_files(documents:Iterable[Document],words:str):#the file name is the match
    for doc in documents:
        if find_text(fold(doc.file_path.as_posix()),words.replace("\\","/")):
            yield Match(doc,0,0)

def around(text, start, end, width=100)->str:
    new_start=widen_start(text,start,width)
    new_end=widen_end(text,end,width)
    piece=text[new_start:start]+"<<<"+text[start:end]+">>>"+text[end:new_end]
    piece=" ".join(piece.split())
    if new_start>0:#more text before
        piece="..."+piece
    if new_end<len(text):
        piece=piece+"..."
    return piece

def sentence_around(text:str,start:int,end:int)->tuple[int,int]:
    left=text.rfind("\n",0,start)+1#if it doesnt find then -1+1=0 start
    right=text.find("\n",end)
    if right==-1:#last line
        right=len(text)
    cut=0
    for match in re.finditer(r"[.!?;]\s+",text[left:start]):#start of sentence
        cut=match.end()
    left+=cut
    match=re.search(r"[.!?;]\s",text[end:right])
    if match:
        right=end+match.start()+1#end of sentence
    while left<start and text[left].isspace():#we remove white space
        left+=1
    while right>end and text[right-1].isspace():
        right-=1
    return left,right

def find_answer(text:str,start:int,end:int,answer:str,near:int=1000)->tuple[int,int]|None:
    if not answer.strip():
        return sentence_around(text,start,end)
    left=max(0,start-near)
    best=None
    for a,b in find_text(fold(text[left:end+near]),answer):
        place=(left+a,left+b)
        if best is None or abs(place[0]-start)<abs(best[0]-start):#closer to match
            best=place
    return best

def make_span(match:Match)->GoldSpan:
    return GoldSpan(file_path=match.document.file_path,char_start=match.start,char_end=match.end,text=match.document.raw_text[match.start:match.end],sha256=match.document.sha256)

def next_qid(queries:list[Query])->str:
    max=0
    for query in queries:
        if query.qid:
            id=int(query.qid[1:])
            if id>max:
                max=id
    return f"q{max+1:03d}"#even 1 will be written as 001

def load_queries(path)->list[Query]:
    if not Path(path).exists():
        return []
    return load_jsonl(Query,Path(path))

def save_queries(queries:list[Query],path):
    path=Path(path)#make sure its the correct type
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+".temp")
    save_jsonl(queries,temp)
    temp.replace(path)

def key_term_place(key_term:str,gold:list[GoldSpan])->str|None:#where gold is located
    in_text=any(find_text(fold(span.text),key_term) for span in gold)
    in_path=any(find_text(fold(span.file_path.as_posix()),key_term.replace("\\","/")) for span in gold)
    if in_text and in_path:
        return "both"
    if in_text:
        return "content"
    if in_path:
        return "path"
    return None

def missing_types(queries:list[Query])->dict[str,list[str]]:
    written={}
    for query in queries:
        written.setdefault(query.topic_id,set()).add(query.evidence_type)
    missing={}
    for topic in sorted(written):
        types=[kind for kind in TYPES[:3] if kind not in written[topic]]#check if a topic has all types
        if types:
            missing[topic]=types
    return missing

def check_queries(queries:list[Query],documents:Iterable[Document])->list[str]:
    by_path={doc.file_path:doc for doc in documents}
    problems=[]
    seen=set()
    for query in queries:
        if query.qid in seen:#duplicate qid
            problems.append(f"{query.qid}: more than one question has this number")
        seen.add(query.qid)
        if not query.gold:
            problems.append(f"{query.qid}: no answer")
        for span in query.gold:
            problem=check_span(span,by_path.get(span.file_path))
            if problem:
                problems.append(f"{query.qid}: {problem}")
        if query.evidence_type=="lexical" and (not query.key_term or key_term_place(query.key_term,query.gold)!=query.key_term_loc or query.key_term_loc is None):
            problems.append(f"{query.qid}: the key term {query.key_term} is not where it was")
    return problems

def check_span(span:GoldSpan,doc:Document|None)->str:
    if doc is None:
        return f"{span.file_path} is not in the documents"
    if doc.sha256!=span.sha256:
        return f"{span.file_path} changed after the question was written"
    if span.char_start==span.char_end==0 and not span.text:#the whole file
        if span.sha256==EMPTY_FILE:
            return f"{span.file_path} is empty, it cannot be an answer"
        if doc.raw_text.strip():
            return f"{span.file_path} has text, the answer must be a part of it"
        return ""
    if not 0<=span.char_start<span.char_end<=len(doc.raw_text):
        return f"the answer is outside of {span.file_path}"
    if doc.raw_text[span.char_start:span.char_end]!=span.text:
        return f"the text of {span.file_path} is not the same at the answer"
    return ""

def split_topics(queries:list[Query],seed:int)->None:
    rng=random.Random(seed)
    topic_split={}
    for query in queries:
        if query.split:
            topic_split[query.topic_id]=query.split#so we dont change something on accident
    new_topics=[]
    for query in queries:
        if query.topic_id not in topic_split and query.topic_id not in new_topics:#each topic once
            new_topics.append(query.topic_id)
    lucky=0
    for i,topic in enumerate(new_topics):
        if i%4==0:#new every 4
            lucky=rng.randrange(4)
        if i%4==lucky:
            topic_split[topic]="dev"
        else:
            topic_split[topic]="test"
    for query in queries:
        query.split=topic_split[query.topic_id]
