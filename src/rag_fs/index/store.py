import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from rag_fs.index.keyword import KeywordIndex
from rag_fs.index.greeklish import GreeklishLookup,expand_query,general_words,question_language
from rag_fs.index.typos import TypoIndex
from rag_fs.index.tokenizer import TokenizerOptions,tokenize
from rag_fs.models import UserError,safe_path

VERSION=1
T=TypeVar("T")#stops pyright warning nothing else

def save_labeled(path:Path,label:dict,thing)->None:
    with safe_path(path) as temp,temp.open("wb") as f:
        pickle.dump(label,f)
        pickle.dump(thing,f)

def load_labeled(path:Path,label:dict,kind:type[T],command:str)->T:
    if not path.is_file():
        raise UserError(f"{path} couldnt be located, run {command} first")
    thing:object=None
    try:
        with path.open("rb") as f:
            if pickle.load(f)==label:#if the label doesnt match then we skip reading the big part
                thing=pickle.load(f)
    except Exception as e:
        raise UserError(f"invalid file,run {command} again") from e
    if not isinstance(thing,kind):#wrong label or something else inside
        raise UserError(f"invalid file,run {command} again")
    return thing

@dataclass
class SearchIndex:
    keyword:KeywordIndex
    lookup:GreeklishLookup
    typos:TypoIndex

    @classmethod
    def build(cls,chunks,options=TokenizerOptions(),workers=1):
        keyword=KeywordIndex.build(chunks,options,workers)
        freq=keyword.document_frequencies()
        greeklish=GreeklishLookup(freq)
        typos=TypoIndex(freq)
        return cls(keyword,greeklish,typos)

    def save(self,path:Path,source:str):
        save_labeled(path,{"version": VERSION,"source": source},self)#source is hash so we know if it changes

    @classmethod
    def load(cls,path:Path,source:str):
        return load_labeled(path,{"version": VERSION,"source": source},cls,"index")

    def search(self,question,n:int=10):
        tokens=tokenize(question,self.keyword.options)
        general=general_words()
        greeklish=question_language(question,self.lookup,general)=="greeklish"
        expanded=expand_query(tokens,self.lookup,self.typos,None if greeklish else general)
        return self.keyword.search(expanded,n)#n is the number of anwsers
