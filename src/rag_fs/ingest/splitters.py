import re
from rag_fs.models import UserError

WORD=re.compile(r"\S+")

def trimmed(text:str,start:int,end:int)->tuple[int,int]:#removes whitespace and gets a part of the raw text
    while start<end and text[start].isspace():
        start+=1
    while end>start and text[end-1].isspace():
        end-=1
    return start,end

def split_windows(text, start, end, words:int, overlap) -> list[tuple[int,int]]:
    if words<1 or overlap<0:
        raise UserError(f"Values words and overlap should not be negative, current: {words}, {overlap}")
    step=words-round(words*overlap)
    if step<1:
        raise UserError(f"Chunking step has invalid value of {step}, the overlap {overlap} consumes the whole window")
    found_words=[]
    for match in WORD.finditer(text,start,end):
        found_words.append((match.start(),match.end()))
    windows=[]
    first_index=0
    while first_index<len(found_words):
        last=min(first_index+words,len(found_words))-1#in case the last chunk doesnt have enough words
        windows.append((found_words[first_index][0],found_words[last][1]))
        if first_index+words>=len(found_words):#last word
            break
        first_index+=step
    return windows

def split_lines(text:str,start:int,end:int,words:int,overlap:float)->list[tuple[int,int]]:#plain text, blocks of whole lines 
    pieces=[]
    for block_s,block_e in split_blocks(text,start,end,words):
        if len(text[block_s:block_e].split())>words:#a line longer than the limit is cut into windows
            pieces.extend(split_windows(text,block_s,block_e,words,overlap))
        else:
            pieces.append((block_s,block_e))
    return pieces

def split_rows(text:str, start:int, end:int, rows:int, words:int) -> list[tuple[int,int]]:
    if rows<1 or words<1:
        raise UserError(f"Split rows couldnt work because it needs values of at least 1, current: {rows}, {words}")
    groups=[]
    group_s=0#start
    group_e=0#end
    group_rows=0
    group_words=0
    position=start#line
    for line in text[start:end].split("\n"):
        line_s,line_e=trimmed(text,position,position+len(line))
        position+=len(line)+1
        if line_s==line_e:#empty line is not a row
            continue
        line_words=len(text[line_s:line_e].split())
        if group_rows>0 and (group_rows==rows or group_words+line_words>words):#full group we close it
            groups.append((group_s,group_e))
            group_rows=0
            group_words=0
        if group_rows==0:#new group starts with this line
            group_s=line_s
        group_e=line_e
        group_rows+=1
        group_words+=line_words
    if group_rows>0:#the last group
        groups.append((group_s,group_e))
    return groups

def code_blocks(text:str,start:int,end:int)->list[list[int]]:
    blocks=[]
    position=start
    prev_empty=True
    for line in text[start:end].split("\n"):
        line_s,line_e=trimmed(text,position,position+len(line))
        if line_s==line_e:
            prev_empty=True
        else:
            words=len(text[line_s:line_e].split())
            if prev_empty:#we start new block
                blocks.append([line_s,line_e,words,line_s-position])
            else:#we add to the last one
                blocks[-1][1]=line_e
                blocks[-1][2]+=words
            prev_empty=False
        position+=len(line)+1
    return blocks

def split_blocks(text:str,start:int,end:int,words:int)->list[tuple[int,int]]:
    if words<1:
        raise UserError(f"In split_blocks words should be at least 1, current: {words}")
    pieces=[]
    group=[]
    for block in code_blocks(text,start,end):
        if block[2]>words:#bigger than limit
            if group:#we close the group if open
                pieces.append((group[0][0],group[-1][1]))
                group=[]
            pieces.extend(split_rows(text,block[0],block[1],words,words))
            continue
        while group and sum(b[2] for b in group)+block[2]>words:#out of limit
            starts=group[1:]+[block]#we can cut before any of these blocks
            least=min(b[3] for b in starts)
            cut=[b for b in starts if b[3]==least][-1]
            if cut is block:
                pieces.append((group[0][0],group[-1][1]))
                group=[]
            else:
                index=group.index(cut)
                pieces.append((group[0][0],group[index-1][1]))
                group=group[index:]
        group.append(block)
    if group:
        pieces.append((group[0][0],group[-1][1]))
    return pieces
