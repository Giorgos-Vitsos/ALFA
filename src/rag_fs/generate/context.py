from pathlib import Path
from rag_fs.config import ContextConfig
from rag_fs.models import Chunk,Hit,Source

def widen(text:str,start:int,end:int,margin:int,whole:int)->tuple[int,int]:
    if len(text)<=whole:#we return small files whole
        return 0,len(text)
    return widen_start(text,start,margin),widen_end(text,end,margin)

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

def join_spans(spans:list[tuple[int,int]])->list[tuple[int,int]]:#fixes chunks from same file
    joined=[]
    for start,end in spans:
        apart=[]
        place=None
        for old_start,old_end in joined:
            if old_start<=end and start<=old_end:#overlap
                start=min(start,old_start)#we keep the biggest context
                end=max(end,old_end)
                if place is None:
                    place=len(apart)#we will replace it
            else:
                apart.append((old_start,old_end))
        if place is None:#new context
            place=len(apart)#we add it at the end
        apart.insert(place,(start,end))
        joined=apart
    return joined

def join_files(places:list[tuple[Path,int,int]])->list[tuple[Path,int,int]]:#joins files that show the same chunk
    by_file={}
    for path,start,end in places:
        by_file.setdefault(path,[]).append((start,end))
    joined=[]
    for path,start,end in places:
        for new_start,new_end in join_spans(by_file[path]):
            if new_start<=start and end<=new_end and (path,new_start,new_end) not in joined:
                joined.append((path,new_start,new_end))
    return joined

def total_chars(places:list[tuple[Path,int,int]])->int:#text that is in two places counts once
    return sum(end-start for _,start,end in join_files(places))

def build_sources(hits:list[Hit],chunks:dict[str,Chunk],texts:dict[Path,str],config:ContextConfig,modified:dict[Path,float]|None=None)->list[Source]:
    places=[]
    wide=[]#the chunks we can use with their texts
    seen={}
    for hit in hits:
        chunk=chunks[hit.chunk_id]
        path,start,end=chunk.file_path,chunk.char_start,chunk.char_end
        if path not in texts or texts[path][start:end]!=chunk.text:
            raise ValueError(f"the text of {path} is not the one that was chunked, run chunk again")
        wide_start,wide_end=widen(texts[path],start,end,config.margin,config.whole_file)
        wide_text=texts[path][wide_start:wide_end]
        if wide_text.strip() and seen.get(wide_text,path)!=path:#a copy
            continue
        if not places:#first always in
            end=min(end,start+config.max_chars)#if it doesnt fit we cut it
        if total_chars(places+[(path,start,end)])<=config.max_chars:#we try if it fits
            places.append((path,start,end))
            wide.append((path,wide_start,wide_end))
            seen[wide_text]=path
    for i in range(len(places)):#we add the text
        wider=places.copy()
        wider[i]=wide[i]
        if total_chars(wider)<=config.max_chars:
            places=wider
    sources=[]
    if modified is None:
        modified={}
    for number,(path,start,end) in enumerate(join_files(places),start=1):
        sources.append(Source(number=number,file_path=path,char_start=start,char_end=end,text=texts[path][start:end],last_modified=modified.get(path)))
    return sources
