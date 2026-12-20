import re
from collections.abc import Iterable
from rag_fs.index.tokenizer import normalize
from dataclasses import dataclass
from rag_fs.models import Document,GoldSpan,Query,load_jsonl,save_jsonl
from rag_fs.generate.context import widen_start,widen_end
from pathlib import Path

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