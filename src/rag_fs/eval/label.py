import re
from collections.abc import Iterable
from rag_fs.index.tokenizer import normalize
from dataclasses import dataclass
from rag_fs.models import Document
from rag_fs.generate.context import widen_start,widen_end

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

