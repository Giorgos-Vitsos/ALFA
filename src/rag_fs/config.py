from dataclasses import dataclass, field
from pathlib import Path
import yaml
import logging

log=logging.getLogger(__name__)

def check_whole(name:str,value,least:int=1)->None:
    if type(value) is not int or value<least:
        raise ValueError(f"{name} in yaml should be an integer with value {least} or more")

@dataclass(frozen=True)
class CorpusConfig:
    roots: list[Path] = field(default_factory=list)
    ignore_dirs: list[str] = field(default_factory=lambda: [
        ".git", ".venv", ".ssh", ".cache", "__pycache__", "node_modules",".pytest_cache",".mypy_cache","*.egg-info",
        "__MACOSX", ".ipynb_checkpoints", ".idea", ".vscode", ".vs", ".settings", ".metadata", ".gradle", "cmake-build-*",
        "nbproject"
    ])
    ignore_globs: list[str] = field(default_factory=lambda: [
        "*.temp", "*.log", "*.iso", ".env*", "*.pem", "id_rsa*",
        "desktop.ini", "Thumbs.db", ".DS_Store", "~$*", "._*","*.asset","*.mat","*.anim","*.prefab","*.controller",
        "*.shadergraph","*.unity","*.mixer","*.inputactions","*.iml","*.csproj","*.sln","*.slnx","*.synctex.gz",
        "*.vcproj","*.vcxproj","*.vcxproj.filters","*.user","*.dsp","*.dsw","*.pbxproj","*.plist"
    ])
    ignore_dirs_with: dict[str, list[str]] = field(default_factory=lambda: {#we ignore these dirs only if they are generated with these files
        "Library": ["ArtifactDB", "PackageCache"],
        "Builds": ["UnityPlayer.dll", "*.apk"],
        "UserSettings": ["EditorUserSettings.asset"],
        "Temp": ["UnityLockfile"],
        "build": ["CMakeCache.txt", "build.ninja", "*.class", "*.o", "*.obj"],
        "out": ["*.class", "*.o", "*.obj"],
        "bin": ["*.class", "*.o", "*.obj", "*.pdb"],
        "obj": ["*.o", "*.obj", "project.assets.json"],
    })
    ignore_sidecars: list[str] = field(default_factory=lambda: [#we ignore those files only if the original exists
        "*.meta"
    ])
    max_file_size_mb: int = 50
    max_archive_size_mb: int = 2048
    max_archive_depth: int = 4
    follow_symlinks: bool = False
    read_archives:bool=True
    def __post_init__(self):
        if type(self.read_archives) is not bool:
            raise ValueError("read_archives in yaml should be type: bool")

OCR_ENGINES=("tesseract","none")

@dataclass(frozen=True)
class OCRConfig:
    engine: str="tesseract"
    languages: list[str]=field(default_factory=lambda:[
        "ell","eng"
    ])
    tessdata_dir: str=""#empty means the languages installed with tesseract
    dpi: int=300
    min_confidence: float=60
    min_chars: int=20
    min_image_size: int=300
    def __post_init__(self):
        if self.engine not in OCR_ENGINES:
            raise ValueError(f"OCRConfig has unknown engine: {self.engine}, allowed are: {OCR_ENGINES}")

@dataclass(frozen=True)
class IngestConfig:
    workers: int=2
    cache: str="data/cache.db"
    documents: str="data/documents.jsonl"
    snapshot: str="data/corpus_manifest.json"
    def __post_init__(self):
        if self.workers<1:
            raise ValueError("IngestConfig have too little workers, workers must be 1+")

CHUNKING_ALLOWED_STRATS=("content_aware","naive")       
@dataclass(frozen=True)
class ChunkingConfig:
    strategy: str = "content_aware"
    narrative_words: int = 400
    overlap: float = 0.2
    tabular_rows: int = 20
    grammars: str = "data/grammars"
    chunks_dir: str="data/chunks"
    def __post_init__(self):
        if self.strategy not in CHUNKING_ALLOWED_STRATS:
            raise ValueError(f"ChunkingConfig has unknown strategy: {self.strategy}, allowed are: {CHUNKING_ALLOWED_STRATS}")

@dataclass(frozen=True)
class ModelsConfig:
    embedding: str = "BAAI/bge-m3"
    reranker: str = "BAAI/bge-reranker-v2-m3"
    device: str = "auto"
    batch_size: int = 8#for the embedder
    embedding_max_tokens:int=2048
    reranker_max_tokens:int=1024
    reranker_batch_size:int=8
    def __post_init__(self):
        for name in ("batch_size","embedding_max_tokens","reranker_max_tokens","reranker_batch_size"):
            check_whole(name,getattr(self,name))

MODES=("bm25","dense","hybrid")

@dataclass(frozen=True)
class RetrievalConfig:
    retriever: str = "hybrid"
    rerank: bool = True
    pool_size: int = 30
    top_k: int = 5
    rrf_k: int = 60
    def __post_init__(self):
        if self.retriever not in MODES:
            raise ValueError(f"unknown mode {self.retriever} in retrieval.retriever, use one of {', '.join(MODES)}")
        if type(self.rerank) is not bool:
            raise ValueError("rerank in yaml should be true or false")
        for name,least in [("pool_size",1),("top_k",1),("rrf_k",0)]:
            check_whole(name,getattr(self,name),least)

@dataclass(frozen=True)
class LLMConfig:
    provider: str = "none"
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    max_tokens:int=2048
    temperature:float=0
    timeout:int=300
    def __post_init__(self):
        if self.provider not in ["none","server"]:
            raise ValueError(f"{self.provider} provider in yaml is not recognized, try none or server")
        for name in ("max_tokens","timeout"):
            check_whole(name,getattr(self,name))
        if type(self.temperature) not in (int,float) or not (self.temperature>=0 and self.temperature<=2):
            raise ValueError("temperature in yaml should be an integer or float with value between 0 and 2")
        if self.provider=="none":
            return
        if not str(self.base_url).startswith(("http://","https://")):
            raise ValueError("base_url in yaml should start with http:// or https://")
        if not self.model:
            raise ValueError("model in yaml is empty, write the name of the model")

@dataclass(frozen=True)
class ContextConfig:
    margin:int=300
    whole_file:int=2000
    max_chars:int=12000
    history:int=2
    history_chars:int=1000
    def __post_init__(self):
        for name,least in [("margin",0),("whole_file",0),("max_chars",1),("history",0),("history_chars",1)]:
            check_whole(name,getattr(self,name),least)

@dataclass(frozen=True)
class IndexConfig:
    folder:str="data/index"
    query_log:str="data/queries.txt"
    vector_cache:str="data/vectors.db"

@dataclass(frozen=True)
class EvalConfig:
    queries:str="data/queries.jsonl"
    results:str="results"

@dataclass(frozen=True)
class Config:
    seed: int = 14
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    context: ContextConfig=field(default_factory=ContextConfig)
    ocr: OCRConfig= field(default_factory=OCRConfig)
    ingest: IngestConfig=field(default_factory=IngestConfig)
    index: IndexConfig=field(default_factory=IndexConfig)
    eval: EvalConfig=field(default_factory=EvalConfig)

def merge_list(defaults:list[str],value,name:str)->list[str]:
    if isinstance(value,list):
        return value.copy()
    if not isinstance(value,dict):
        raise ValueError(f"Wrong config input in {name}")
    if value.keys()-{"add","remove"}:
        raise ValueError(f"Invalid values for {name} in config")
    add_values=value.get("add")
    remove_values=value.get("remove")
    if add_values is None:
        add_values=[]
    if remove_values is None:
        remove_values=[]
    if not isinstance(add_values,list):
        raise ValueError(f"'add' must be a list in {name}")
    if not isinstance(remove_values,list):
        raise ValueError(f"'remove' must be a list in {name}")
    conflicts=set(add_values) & set(remove_values)
    if conflicts:
        raise ValueError(f"Found conflicts in {name}: {conflicts}")
    result=defaults.copy()
    for v in remove_values:
        if v not in result:
            log.warning(f"{v} in {name} couldnt be removed")
        else:
            result.remove(v)
    for v in add_values:
        v=v.strip()
        if not v or v in result:#we add only if its valid and not already there
            continue
        result.append(v)
    return result

def load_config(path: str | Path)->Config:
    with open(path,encoding="utf-8") as f:
        data=yaml.safe_load(f) or {}
    allowed=["seed","corpus","chunking","models","retrieval","llm","context","ocr","ingest","index","eval"]
    for key in data:
        if key not in allowed:
            raise ValueError(f"unknown config section {key}")
    corpus_data= dict(data.get("corpus",{}))
    corpus_defaults=CorpusConfig()
    for name in ("ignore_globs", "ignore_dirs"):
        if name in corpus_data:
            corpus_data[name] = merge_list(getattr(corpus_defaults, name), corpus_data[name], name)
    new_roots=[]
    for r in corpus_data.get("roots",[]):#we make strs to paths
        new_roots.append(Path(r).expanduser())
    corpus_data["roots"]=new_roots

    return Config(
        seed=data.get("seed",Config.seed),
        corpus=CorpusConfig(**corpus_data),
        chunking=ChunkingConfig(**data.get("chunking",{})),
        models=ModelsConfig(**data.get("models",{})),
        retrieval=RetrievalConfig(**data.get("retrieval",{})),
        llm=LLMConfig(**data.get("llm",{})),
        context=ContextConfig(**data.get("context",{})),
        ocr=OCRConfig(**data.get("ocr",{})),
        ingest=IngestConfig(**data.get("ingest",{})),
        index=IndexConfig(**data.get("index",{})),
        eval=EvalConfig(**data.get("eval",{}))
    )
