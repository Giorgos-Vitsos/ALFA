from pathlib import Path
import numpy as np
from rag_fs.index.keyword import ChunkRows
from rag_fs.models import Chunk
from rag_fs.index.store import save_labeled,load_labeled

VERSION=1

def normalize(vectors)->np.ndarray:
    vectors=np.array(vectors,dtype=np.float32,copy=True)
    if not np.isfinite(vectors).all():
        raise ValueError("not finite number")
    lengths=np.linalg.norm(vectors,axis=-1,keepdims=True)
    lengths[lengths==0]=1#if its 0 it becomes 1 for division
    return vectors/lengths

class VectorIndex(ChunkRows):
    def __init__(self):
        super().__init__()
        self.matrix=np.zeros((0,0),dtype=np.float32)#each row is the vector of a chunk

    @classmethod
    def build(cls,chunks:list[Chunk],vectors)->"VectorIndex":
        index=cls()
        index.add(chunks,vectors)
        return index

    def add(self,chunks:list[Chunk],vectors)->None:
        if len(chunks)!=len(vectors):
            raise ValueError("every chunk needs one vector")
        if not chunks:
            return
        ids,paths=self.with_new(chunks)
        new=normalize(vectors)
        if len(self)==0:
            self.matrix=new
        else:
            self.matrix=np.vstack([self.matrix,new])#we add them if already exist
        self.chunk_ids,self.file_paths=ids,paths

    def keep_rows(self,keep:list[int])->None:
        self.matrix=self.matrix[keep]

    def search(self,vector,n:int=10)->list[tuple[str,float]]:
        n=min(n,len(self))
        if n<1:#nothing to search
            return []
        scores=np.round(self.matrix@normalize(vector),5)
        cut=np.partition(scores,-n)[-n]#the score of the last one that fits
        hits=[(self.chunk_ids[i],float(scores[i])) for i in np.flatnonzero(scores>=cut)]
        hits.sort(key=lambda hit: (-hit[1],hit[0]))#alphabeticaly on tie breaks
        return hits[:n]

    def save(self,path:Path,source:str,model:str)->None:#model is the signature of the model that made the vectors
        save_labeled(path,{"version": VERSION,"source": source,"model": model},self)

    @classmethod
    def load(cls,path:Path,source:str,model:str)->"VectorIndex":
        return load_labeled(path,{"version": VERSION,"source": source,"model": model},cls,"embed")
