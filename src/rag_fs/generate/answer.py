import time
from collections.abc import Callable
from dataclasses import dataclass
from rag_fs.config import Config
from rag_fs.generate.citations import Citations,check_citations
from rag_fs.generate.context import build_sources
from rag_fs.generate.llm import LLMError,ask
from rag_fs.generate.memory import Memory
from rag_fs.generate.prompt import build_messages
from rag_fs.index.greeklish import general_words,greek_sentence
from rag_fs.models import Chunk,Document,Source
from rag_fs.retrieve.retriever import Retriever
from rag_fs.saved import log_question

@dataclass
class Answer:
    question:str
    sources:list[Source]
    search_ms:float
    text:str=""
    seconds:float|None=None
    citations:Citations|None=None
    error:str=""

class Assistant:
    def __init__(self,retriever:Retriever,mode:str,chunks:dict[str,Chunk],docs:list[Document],config:Config):
        self.retriever=retriever
        self.mode=mode
        self.chunks=chunks
        self.texts={doc.file_path:doc.raw_text for doc in docs}
        self.modified={doc.file_path:doc.last_modified for doc in docs}
        self.config=config
        self.memory=Memory(config.context.history,config.context.history_chars)
        self.has_llm=config.llm.provider!="none"

    def answer(self,question:str,show:Callable[[str],None]|None=None)->Answer:
        result=self.retriever.search(self.memory.search_text(question),self.mode)#with prev questions before so we can have memory
        log_question(question,self.config.index.query_log)#what the user wrote
        sources=build_sources(result.final,self.chunks,self.texts,self.config.context,self.modified)
        asked=greek_sentence(question,self.retriever.index.lookup,general_words()) if self.has_llm else question
        answer=Answer(asked,sources,result.timings["total"])
        if sources and self.has_llm:
            self.ask_llm(answer,show)
        self.memory.remember(asked,answer.text if answer.citations is not None else "")#a failed answer is not remembered
        return answer

    def ask_llm(self,answer:Answer,show:Callable[[str],None]|None)->None:
        start=time.perf_counter()
        try:
            for piece in ask(build_messages(answer.question,answer.sources,self.memory.past),self.config.llm):
                answer.text+=piece
                if show is not None:
                    show(piece)
            answer.citations=check_citations(answer.text,[source.number for source in answer.sources])
        except LLMError as e:
            answer.error=str(e)
        answer.seconds=time.perf_counter()-start
