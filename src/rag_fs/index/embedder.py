from dataclasses import dataclass,replace
import numpy as np
from rag_fs.config import ModelsConfig
from rag_fs.models import UserError

QWEN3_QUERY="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

@dataclass(frozen=True)
class ModelProfile:
    name:str
    query_prefix:str=""
    document_prefix:str=""
    max_tokens:int=2048
    fp16:bool=False

PROFILES={p.name.lower():p for p in [
    ModelProfile("jinaai/jina-embeddings-v5-text-small-retrieval","Query: ","Document: ",fp16=True),
    ModelProfile("BAAI/bge-m3",fp16=True),
    ModelProfile("Qwen/Qwen3-Embedding-0.6B",QWEN3_QUERY,fp16=True),
    ModelProfile("Qwen/Qwen3-Embedding-4B",QWEN3_QUERY,fp16=True),
    ModelProfile("Qwen/Qwen3-Embedding-8B",QWEN3_QUERY,fp16=True),
]}

def profile_for(name,prompts:dict[str, str]|None=None)->ModelProfile:
    if not name.strip():
        raise UserError("embeddings model name is empty")
    if name.lower() in PROFILES:
        return PROFILES[name.lower()]
    if prompts is None:
        prompts={}
    return ModelProfile(name,prompts.get("query",""),prompts.get("document",prompts.get("passage","")))

class ModelNotDownloaded(UserError):
    def __init__(self,model):
        super().__init__(f"the model {model} is not downloaded")
        self.model=model

def load_local(kind:str,name:str,device:str|None):
    import sentence_transformers

    try:
        return getattr(sentence_transformers,kind)(name,device=device,local_files_only=True)#only if its on disk never download without perm
    except OSError as error:#not found
        raise ModelNotDownloaded(name) from error

def load_model(name,device:str|None):
    return load_local("SentenceTransformer",name,device)

class LocalModel:
    def __init__(self,name:str,device:str,batch_size:int,loader):
        self.name=name
        self.batch_size=batch_size
        self.model=loader(name,None if device=="auto" else device)

    def limit_tokens(self,most:int)->None:
        if self.model.max_seq_length is not None:
            most=min(most,self.model.max_seq_length)
        self.model.max_seq_length=most

    def use_fp16(self)->None:
        if str(self.model.device).startswith("cuda"):
            self.model.half()

    def check_numbers(self,numbers:np.ndarray)->None:
        if not np.isfinite(numbers).all():
            raise UserError(f"model {self.name} has broken numbers that can happen from fp16. Try changing to fp32")

class Embedder(LocalModel):
    def __init__(self,config:ModelsConfig,loader=load_model):
        super().__init__(config.embedding,config.device,config.batch_size,loader)
        self.profile=replace(profile_for(config.embedding,self.model.prompts),max_tokens=config.embedding_max_tokens)#replace cause its frozen for safety
        self.limit_tokens(self.profile.max_tokens)
        if self.profile.fp16:#fast mode only if possible and stable
            self.use_fp16()
        self.dimension=self.model.get_embedding_dimension() or 0

    def encode(self,texts,prefix)->np.ndarray:
        if not texts:
            return np.zeros((0,self.dimension),dtype=np.float32)
        vectors=self.model.encode(list(texts),prompt=prefix,batch_size=self.batch_size,show_progress_bar=False)
        vectors=np.asarray(vectors,dtype=np.float32)
        self.check_numbers(vectors)
        return vectors

    def embed_documents(self,texts)->np.ndarray:
        return self.encode(texts,self.profile.document_prefix)

    def embed_query(self,text)->np.ndarray:
        return self.encode([text],self.profile.query_prefix)[0]