import multiprocessing
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from typing import Literal

LETTERS=re.compile(r"[^\W\d_]+")#words without digits
START_METHOD="forkserver"

def strip_accents(text:str,form:Literal["NFKD","NFD"]="NFKD")->str:
    normalized=unicodedata.normalize(form,text)
    output=[]
    for c in normalized:
        if unicodedata.combining(c)==0:#not combining
            output.append(c)
    return "".join(output)

def widen_start(text:str,start:int,margin:int)->int:
    new_start=max(start-margin,0)
    limit=max(new_start-margin,0)#2*margin
    line=text.rfind("\n",max(limit-1,0),new_start)
    if line!=-1:#found new line so we start there
        return line+1
    if limit==0:#start of file
        return 0
    while new_start<start and not text[new_start-1].isspace():#no newline so we start from there without breaking a word
        new_start+=1
    return new_start

def widen_end(text:str,end:int,margin:int)->int:
    new_end=min(end+margin,len(text))
    limit=min(new_end+margin,len(text))
    line=text.find("\n",new_end,limit+1)
    if line!=-1:
        return line
    if limit==len(text):
        return limit
    while new_end>end and not text[new_end].isspace():
        new_end-=1
    return new_end

def worker_pool(workers:int|None,initializer=None)->ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context(START_METHOD),initializer=initializer)
