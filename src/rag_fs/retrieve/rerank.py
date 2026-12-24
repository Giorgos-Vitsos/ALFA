from collections.abc import Sequence
import numpy as np
from rag_fs.config import ModelsConfig
from rag_fs.models import UserError
from rag_fs.index.embedder import LocalModel,load_local

def load_cross_encoder(name,device:str|None):
    return load_local("CrossEncoder",name,device)

class Reranker(LocalModel):
    def __init__(self,config:ModelsConfig,loader=load_cross_encoder):
        if config.reranker.strip()=="":
            raise UserError("no reranker selection found")
        super().__init__(config.reranker,config.device,config.reranker_batch_size,loader)
        self.limit_tokens(config.reranker_max_tokens)
        self.use_fp16()

    def score(self,question:str,texts:Sequence[str])->list[float]:#sequenc anything that is list like
        if not texts:
            return []
        pairs=[(question,text) for text in texts]#chunk and question
        scores=self.model.predict(pairs,batch_size=self.batch_size,show_progress_bar=False)
        scores=np.asarray(scores,dtype=np.float64).reshape(-1)#some models give a col
        if len(scores)!=len(texts):
            raise ValueError(f"model {self.name} gave {len(scores)} scores for {len(texts)} texts")
        self.check_numbers(scores)
        return [float(s) for s in scores]