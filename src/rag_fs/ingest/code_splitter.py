import re
from rag_fs.models import UserError
import tree_sitter_language_pack as grammars
from tree_sitter import Node,Parser
from rag_fs.ingest.splitters import split_rows,trimmed

PARSERS:dict[str,Parser|None]={}
GRAMMARS:dict[str,str|None]={"folder":None}
EXPORT_MACRO=re.compile(rb"\b(?:class|struct)\s+([A-Z][A-Z0-9_]*)\s+(?=[A-Za-z_]\w*\s*(?:final\s*)?[:{])")#class FL_EXPORT Browser {

def use_grammars(folder:str)->None:
    if GRAMMARS["folder"]!=folder:
        grammars.configure(grammars.PackConfig(cache_dir=folder))
        GRAMMARS["folder"]=folder
        PARSERS.clear()

def code_language(ext:str)->str|None:
    name=ext.lstrip(".").lower()
    if name=="h":#.h are read as cpp rather than c
        return "cpp"
    language=grammars.detect_language_from_extension(name)
    if language is None or not grammars.has_language(language):
        return None
    return language

def code_parser(language:str)->Parser|None:
    if language not in PARSERS:
        try:
            PARSERS[language]=grammars.get_parser(language)
        except Exception:#no grammar for this language goes to fallback
            PARSERS[language]=None
    return PARSERS[language]

def node_name(node:Node)->str|None:
    target=node.child_by_field_name("definition") or node#definitions for python code
    name=target.child_by_field_name("name")
    if name is None:
        name=target.child_by_field_name("declarator")#c and c++ keep the name inside declarators
        while name is not None and name.child_by_field_name("declarator") is not None:
            name=name.child_by_field_name("declarator")
    if name is None or name.text is None:
        return None
    return name.text.decode("utf-8","replace").strip() or None

def is_definition(node:Node)->bool:
    value=node.child_by_field_name("value")#const f = () => {...}
    has_body=(node.child_by_field_name("body") is not None or node.child_by_field_name("definition") is not None
              or (value is not None and value.child_by_field_name("body") is not None))
    return has_body and node_name(node) is not None

def node_words(data:bytes,start:int,end:int)->int:
    return len(data[start:end].decode("utf-8","replace").split())

def visible(data:bytes,start:int,end:int)->int:
    return len(data[start:end].translate(None,b" \t\n\r\x0b\x0c"))#no space bytes

def children_hold_all(node:Node,data:bytes)->bool:#a string keeps its text between its children
    inside=sum(visible(data,child.start_byte,child.end_byte) for child in node.children)
    return node.child_count>0 and inside==visible(data,node.start_byte,node.end_byte)

def inner_path(node:Node,path:list[str])->list[str]:#the path of names inside a node that is opened
    name=node_name(node)
    if not name or node.type.startswith("preproc") or (path and path[-1]==name):##ifndef A_H is not a name, logo > logo is one
        return path
    return path+[name]#a definition, or a big named array: static char logo[]={...}

def code_atoms(node:Node,data:bytes,words:int,path:list[str],atoms:list[tuple[Node,list[str]]])->None:
    for child in node.children:
        if node_words(data,child.start_byte,child.end_byte)<=words or not children_hold_all(child,data):
            atoms.append((child,path))
        else:#too big so we check inside for smaller parts
            inner=inner_path(child,path)
            code_atoms(child,data,words,inner,atoms)

def definition_names(node:Node,path:list[str])->list[str]:#also inside #ifndef, extern "C", templates, export
    names=[]
    pending=[node]#a stack instead of recursion because long expressions can be very deep
    while pending:
        current=pending.pop()
        name=node_name(current)
        if name and is_definition(current):
            names.append(" > ".join(path+[name]))
        else:
            pending.extend(reversed(current.children))
    return names

def group_title(group:list[tuple[Node,list[str]]])->str:
    names=[]
    for node,path in group:
        names.extend(definition_names(node,path))
    if names:
        return ", ".join(dict.fromkeys(names))#each name once, in order
    deepest=max(group,key=lambda atom:len(atom[1]))#the first of the longest paths
    return " > ".join(deepest[1])

def char_at(data:bytes,byte:int)->int:
    return len(data[:byte].decode("utf-8","replace"))

def code_piece(text:str,data:bytes,group:list[tuple[Node,list[str]]])->tuple[int,int,str]:
    start,end=trimmed(text,char_at(data,group[0][0].start_byte),char_at(data,group[-1][0].end_byte))
    return (start,end,group_title(group))

def line_cut(group:list[tuple[Node,list[str]]],node:Node)->int|None:
    following=[atom[0] for atom in group[1:]]+[node]#we can cut before any of these
    for keep_comments in (True,False):#first try to keep each comment with the code after it
        for index in range(len(group),0,-1):#the latest place first
            if following[index-1].start_point[0]>group[index-1][0].end_point[0]:
                if keep_comments and leading_comment(group,index-1):
                    continue
                return index
    return None

def leading_comment(group:list[tuple[Node,list[str]]],index:int)->bool:#a comment on its own line describes what follows
    node=group[index][0]
    if "comment" not in node.type:
        return False
    return index==0 or group[index-1][0].end_point[0]<node.start_point[0]

def hide_macros(data:bytes)->bytes:#spaces in place of the macro so the same length keeps every position
    return EXPORT_MACRO.sub(lambda m:m.group(0)[:m.start(1)-m.start()]+b" "*(m.end(1)-m.start(1))+m.group(0)[m.end(1)-m.start():],data)

def split_code(text:str,language:str,words:int)->list[tuple[int,int,str]]|None:
    if words<1:
        raise UserError(f"In split_code words should be at least 1, current: {words}")
    parser=code_parser(language)
    if parser is None:
        return None
    data=text.encode("utf-8")
    if language in ("c","cpp"):
        data=hide_macros(data)
    tree=parser.parse(data)#the code tree
    atoms=[]
    code_atoms(tree.root_node,data,words,[],atoms)
    pieces=[]
    group=[]
    pending=atoms[::-1]#the last is the pending
    while pending:
        atom=pending.pop()
        node,path=atom
        if node_words(data,node.start_byte,node.end_byte)>words:
            if group:
                pieces.append(code_piece(text,data,group))
                group=[]
            start,end=char_at(data,node.start_byte),char_at(data,node.end_byte)
            for row_s,row_e in split_rows(text,start,end,words,words):
                pieces.append((row_s,row_e," > ".join(path)))
            continue
        while group and node_words(data,group[0][0].start_byte,node.end_byte)>words:
            cut=line_cut(group,node)
            if cut is None:
                break
            pieces.append(code_piece(text,data,group[:cut]))
            group=group[cut:]
        if group and node_words(data,group[0][0].start_byte,node.end_byte)>words and children_hold_all(node,data):
            inner=inner_path(node,path)#it does not fit so we open it
            for child in reversed(node.children):
                pending.append((child,inner))
            continue
        group.append(atom)
    if group:
        pieces.append(code_piece(text,data,group))
    return whole_lines(text,pieces)

def whole_lines(text:str,pieces:list[tuple[int,int,str]])->list[tuple[int,int,str]]:
    result=[]
    for start,end,title in pieces:
        while result and "\n" not in text[result[-1][1]:start]:#the last piece ends on the line where this one starts
            line_start,_=trimmed(text,text.rfind("\n",0,start)+1,start)#the whole line goes to this piece
            last_s,last_e,last_title=result.pop()
            last_s,last_e=trimmed(text,last_s,min(last_e,line_start))
            start=min(start,line_start)
            if last_s<last_e:
                result.append((last_s,last_e,last_title))
                break
        result.append((start,end,title))
    return result
