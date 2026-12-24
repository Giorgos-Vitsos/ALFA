import math
import re
import statistics
from rag_fs.models import Document,Chunk
from rag_fs.config import ChunkingConfig
from rag_fs.ingest.code_splitter import code_language,split_code,use_grammars
from rag_fs.ingest.filetypes import HEADING_EXT
from rag_fs.ingest.splitters import split_blocks,split_lines,split_rows,split_windows,trimmed

HEADING=re.compile(r"(#{1,6}) (.*)")
FENCE="```"#code block

def add_section(sections:list[tuple[int,int,str]],text:str,start:int,end:int,title:str)->None:
    start,end=trimmed(text,start,end)
    if start<end:
        sections.append((start,end,title))

def split_sections(text:str)->list[tuple[int,int,str]]:
    sections=[]
    trail=[]#the info of the above section
    start=0
    title=""
    position=0
    inside_code=False
    lone=False#the section has only its heading so far
    for line in text.split("\n"):
        if inside_code:
            if line==FENCE:#we need to close ```
                inside_code=False
            lone=False
        elif line.startswith(FENCE):#or start ```
            inside_code=True
        else:
            match=HEADING.fullmatch(line)
            if match and match.group(2).strip():
                level=len(match.group(1))
                if not (lone and level>trail[-1][0]):#a heading alone joins the deeper heading after it
                    add_section(sections,text,start,position,title)#new heading closes the last section
                    start=position
                while trail and trail[-1][0]>=level:
                    trail.pop()
                trail.append((level,match.group(2).strip()))
                title=" > ".join(name for _,name in trail)
                lone=True
            elif line.strip():
                lone=False
        position+=len(line)+1
    add_section(sections,text,start,len(text),title)
    return sections

def make_chunk(doc:Document,start,end,title,strategy:str)->Chunk:
    file_path_txt=doc.file_path.as_posix()
    text=doc.raw_text[start:end]
    index_text=f"File: {file_path_txt}\n"
    if title:
        index_text+=f"Section: {title}\n"
    index_text+="\n"+text
    chunk_id=f"{file_path_txt}#{start}-{end}"
    return Chunk(chunk_id=chunk_id,file_path=doc.file_path,char_start=start,char_end=end,text=text,index_text=index_text,content_type=doc.content_type,chunk_strategy=strategy)

def chunk_doc(doc:Document,config:ChunkingConfig)->list[Chunk]:
    if not doc.raw_text.strip():
        return [make_chunk(doc,0,0,"",config.strategy)]
    if config.strategy=="naive":
        chunks=[]
        for start,end in split_windows(doc.raw_text,0,len(doc.raw_text),config.narrative_words,config.overlap):
            chunks.append(make_chunk(doc,start,end,"",config.strategy))
        return chunks
    if doc.content_type=="code":#code is never cut at headings: a comment like "# load" is not one
        use_grammars(config.grammars)
        language=code_language(doc.ext)
        code_pieces=split_code(doc.raw_text,language,config.narrative_words) if language else None
        if code_pieces is None:#no grammar: blocks between empty lines
            code_pieces=[(start,end,"") for start,end in split_blocks(doc.raw_text,0,len(doc.raw_text),config.narrative_words)]
        return [make_chunk(doc,start,end,title,config.strategy) for start,end,title in code_pieces]
    parsed=doc.ext.lower() in HEADING_EXT#only these parsers write headings, in plain text "# " is a comment 
    if parsed:
        sections=split_sections(doc.raw_text)
    else:
        start,end=trimmed(doc.raw_text,0,len(doc.raw_text))
        sections=[(start,end,"")]
    chunks=[]
    for start,end,title in sections:
        if doc.content_type=="tabular":#we cut tables
            pieces=split_rows(doc.raw_text,start,end,config.tabular_rows,config.narrative_words)
        elif parsed:
            pieces=split_windows(doc.raw_text,start,end,config.narrative_words,config.overlap)
        else:
            pieces=split_lines(doc.raw_text,start,end,config.narrative_words,config.overlap)
        for piece_s,piece_e in pieces:
            chunks.append(make_chunk(doc,piece_s,piece_e,title,config.strategy))
    return chunks

def summary(values)->dict:
    if not values:
        return {
            "mean": 0,
            "median": 0,
            "p90": 0
        }
    values=sorted(values)
    p90=math.ceil(len(values)*90/100)#90%
    mean=statistics.fmean(values)
    median=statistics.median(values)
    return {
        "mean": mean,
        "median": median,
        "p90": values[p90-1]
    }

def length_stats(chunks:list[Chunk])->dict:
    texts=[]
    chars=[]
    words=[]
    for c in chunks:
        if c.text:
            texts.append(c.text)          
    chunks_count=len(chunks)
    empty_count=chunks_count-len(texts)
    for text in texts:
        chars.append(len(text))
        words.append(len(text.split()))
    return {
        "chunks": chunks_count,
        "empty": empty_count,
        "chars": summary(chars),
        "words": summary(words)
    }

def by_type(chunks:list[Chunk])->dict[str,list[Chunk]]:
    groups={}
    for chunk in chunks:
        groups.setdefault(chunk.content_type,[]).append(chunk)
    return {kind:groups[kind] for kind in sorted(groups)}

def chunk_stats(chunks:list[Chunk],documents:int,config:ChunkingConfig)->dict:
    return {
        "strategy": config.strategy,
        "settings": {"narrative_words": config.narrative_words, "overlap": config.overlap, "tabular_rows": config.tabular_rows},
        "documents": documents,
        "all": length_stats(chunks),
        "by_type": {kind:length_stats(group) for kind,group in by_type(chunks).items()},
    }
