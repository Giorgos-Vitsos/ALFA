import re

from rag_fs.generate.citations import CITATION

MARK=re.compile(r"\s*"+CITATION.pattern)

def short_answer(answer:str,max_chars:int)->str:
    text=" ".join(MARK.sub("",answer).split())
    if len(text)<=max_chars:
        return text
    cut=text[:max_chars+1]
    space=cut.rfind(" ")
    if space>0:#we cut without cuttin a word
        return cut[:space]+" …"
    return text[:max_chars]+" …"

class Memory:
    def __init__(self,turns:int,max_chars:int):
        self.turns=turns
        self.max_chars=max_chars
        self.past:list[tuple[str,str]]=[]

    def remember(self,question:str,answer:str)->None:
        if self.turns==0:
            return
        self.past=self.past+[(question.strip(),short_answer(answer,self.max_chars))]
        self.past=self.past[-self.turns:]

    def clear(self)->None:
        self.past=[]

    def search_text(self,question:str)->str:
        questions=[]
        for old_question,_ in self.past:
            questions.append(old_question)
        return " ".join(questions+[question])
