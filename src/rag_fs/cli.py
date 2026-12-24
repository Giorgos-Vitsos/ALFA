from pathlib import Path
from collections import Counter
import argparse
import sys
from rag_fs.config import ChunkingConfig,Config,CorpusConfig,load_config
from rag_fs.ingest.file_scanner import ScannerResult,file_sha256,scan
from rag_fs.ingest.snapshot import build_snapshot,compare_snapshot,read_snapshot,write_snapshot
from rag_fs.models import Document,save_jsonl,load_jsonl,Chunk
from rag_fs.index.store import SearchIndex
from rag_fs.logs import show_warnings
import json
import random
import time

STATUSES=["ok","ocr","empty","failed","unsupported"]

def main(argv:list[str]|None=None):
    show_warnings()
    parser=argparse.ArgumentParser(description="ALFA: Ask Local Files Anything")
    commands=parser.add_subparsers(dest="command",required=True)
    scan_cmd=commands.add_parser("scan",help="report what the file scanner finds")
    scan_cmd.add_argument("roots",nargs="+",type=Path)
    scan_cmd.add_argument("--max-mb",type=int,default=CorpusConfig.max_file_size_mb)
    ingest_cmd=commands.add_parser("ingest",help="read the corpus into documents")
    ingest_cmd.add_argument("config",type=Path)
    ingest_cmd.add_argument("--rebuild",nargs="*",metavar="EXT",help="read these extensions again, or everything without any")
    show_cmd=commands.add_parser("show",help="show the parsed text")
    show_cmd.add_argument("config",type=Path)
    show_cmd.add_argument("file",nargs="?",default=None)
    show_cmd.add_argument("--status",choices=STATUSES)
    show_cmd.add_argument("--quality",action="store_true",default=False)
    show_cmd.add_argument("--chunks",action="store_true",default=False)
    chunk_cmd=commands.add_parser("chunk", help="chunks the parsed data")
    chunk_cmd.add_argument("config",type=Path)
    chunk_cmd.add_argument("--sample",type=int,metavar="N",help="returns samples of the chunking")
    freeze_cmd=commands.add_parser("freeze",help="save the list of corpus files and their hashes")
    freeze_cmd.add_argument("config",type=Path)
    freeze_cmd.add_argument("--force",action="store_true",default=False,help="replace a snapshot that exists")
    verify_cmd=commands.add_parser("verify",help="check the corpus against the snapshot")
    verify_cmd.add_argument("config",type=Path)
    verify_cmd.add_argument("--list",action="store_true",default=False,help="also print which files changed")
    index_cmd=commands.add_parser("index",help="build the search index from the chunks")
    index_cmd.add_argument("config",type=Path)
    embed_cmd=commands.add_parser("embed",help="make the vectors of the chunks for the dense search")
    embed_cmd.add_argument("config",type=Path)
    search_cmd=commands.add_parser("search",help="find the chunks that match a question")
    search_cmd.add_argument("config",type=Path)
    search_cmd.add_argument("question",nargs="*")
    search_cmd.add_argument("-n",type=int,default=None,help="how many results, without it top_k of the yaml")
    search_cmd.add_argument("--text",action="store_true",default=False,help="also print the text of each result")
    search_cmd.add_argument("--mode",choices=["bm25","dense","hybrid"],default=None,help="without it, the retriever of the yaml")
    search_cmd.add_argument("--rerank",action=argparse.BooleanOptionalAction,default=None,help="if the answer will use reranking or no, None will use the yaml")
    ask_cmd=commands.add_parser("ask",help="answer a question from your files, with the sources")
    ask_cmd.add_argument("config",type=Path)
    ask_cmd.add_argument("question",nargs="*")
    label_cmd=commands.add_parser("label",help="write questions with their answers, for the evaluation")
    label_cmd.add_argument("config",type=Path)
    label_cmd.add_argument("--author",default=None,help="who writes the questions, without it you are asked")
    label_other=label_cmd.add_mutually_exclusive_group()
    label_other.add_argument("--list",action="store_true",default=False,help="print the questions and how many of each kind")
    label_other.add_argument("--check",action="store_true",default=False,help="check that every answer is still in its place")
    label_other.add_argument("--split",action="store_true",default=False,help="put every topic in dev (to choose the settings) or test (for the final numbers)")
    label_other.add_argument("--delete",metavar="ID",default=None,help="delete a question, for example q012")
    eval_cmd=commands.add_parser("eval",help="search the questions of label in every way and measure how often the answer is found")
    eval_cmd.add_argument("config",type=Path)
    eval_cmd.add_argument("--split",choices=["dev","test"],default="dev",help="dev to choose the settings, test only once for the final numbers")
    eval_cmd.add_argument("--mode",choices=["bm25","dense","hybrid"],default=None,help="without it, all three")
    eval_cmd.add_argument("--rerank",action=argparse.BooleanOptionalAction,default=None,help="without it, both with and without the reranker")
    eval_cmd.add_argument("--name",default=None,help="name of the files with the results, without it the split and the time")
    tune_cmd=commands.add_parser("tune",help="try other settings on the dev questions, one change at a time, to choose the best")
    tune_cmd.add_argument("config",type=Path)
    tune_cmd.add_argument("--pool-size",type=int,nargs="+",metavar="N",help="values to try, for example 20 50")
    tune_cmd.add_argument("--rrf-k",type=int,nargs="+",metavar="N")
    tune_cmd.add_argument("--narrative-words",type=int,nargs="+",metavar="N",help="needs new chunks and new vectors, so it is slow")
    tune_cmd.add_argument("--overlap",type=float,nargs="+",metavar="X",help="also slow")
    tune_cmd.add_argument("--tabular-rows",type=int,nargs="+",metavar="N",help="also slow")
    tune_cmd.add_argument("--mode",choices=["bm25","dense","hybrid"],default=None,help="without it, all three")
    tune_cmd.add_argument("--rerank",action=argparse.BooleanOptionalAction,default=None,help="without it, both with and without the reranker")
    compare_cmd=commands.add_parser("compare",help="read the results of eval and show which way of searching is better")
    compare_cmd.add_argument("results",type=Path,help="the csv that eval saved")
    compare_cmd.add_argument("--metric",choices=["recall","hit@1","hit@5","mrr","mrr-found","ndcg","ms"],default="mrr",help="without it, mrr")
    compare_cmd.add_argument("--by",choices=["type","language","key-term"],default="type",help="how to group the questions, without it by type")

    args=parser.parse_args(argv)
    if args.command=="scan":
        run_scan(args)
    elif args.command=="ingest":
        run_ingest(args,parser)
    elif args.command=="show":
        run_show(args,parser)
    elif args.command=="chunk":
        run_chunk(args,parser)
    elif args.command=="freeze":
        run_freeze(args,parser)
    elif args.command=="verify":
        run_verify(args,parser)
    elif args.command=="index":
        run_index(args,parser)
    elif args.command=="embed":
        run_embed(args,parser)
    elif args.command=="search":
        run_search(args,parser)
    elif args.command=="ask":
        run_ask(args,parser)
    elif args.command=="label":
        run_label(args,parser)
    elif args.command=="eval":
        run_eval(args,parser)
    elif args.command=="tune":
        run_tune(args,parser)
    elif args.command=="compare":
        run_compare(args,parser)

def run_show(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.ingest.quality import quality_reasons
    config=load_config(args.config)
    if sum([args.file is not None,args.status is not None,args.quality])!=1:
        parser.error("Wrong number of arguments give one of: a file, --status, --quality")
    if args.chunks and args.file is None:
        parser.error("--chunks needs a file")
    out=Path(config.ingest.documents)
    if not out.is_file():
        parser.error("No parsed text, run ingestion first")
    docs=load_jsonl(Document,out)
    if args.status is not None:
        paths=[]
        for doc in docs:
            if doc.parse_status==args.status:
                paths.append(str(doc.file_path))
        for path in sorted(paths):#all with the status asked
            print(path)
    elif args.quality:
        for doc in sorted(docs,key=lambda d: str(d.file_path)):
            reasons=quality_reasons(doc)
            if reasons:
                print(f"{doc.file_path}: {', '.join(reasons)}")
    else:
        found=[]
        for doc in docs:
            if str(doc.file_path)==args.file or doc.file_path.name==args.file:
                found.append(doc)
        if not found:
            parser.error(f"No {args.file} was found in the parsed files")
        for doc in found:
            if args.chunks:
                print_chunks(doc,config.chunking)
            else:
                print_doc(doc)

def print_doc(doc:Document)->None:
    from rag_fs.ingest.quality import quality_reasons
    text=doc.raw_text
    print(f"{doc.file_path}    ({doc.root_id})")
    print()
    print(f"status:{doc.parse_status}    type:{doc.content_type}    len:{len(text)}")
    reasons=quality_reasons(doc)
    if reasons:
        print(f"quality:{', '.join(reasons)}")
    print()
    print(text)

def run_freeze(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    if not config.corpus.roots:
        parser.error("The config has no corpus roots")
    snapshot=build_snapshot(scan(config.corpus).files)
    path=Path(config.ingest.snapshot)
    try:
        write_snapshot(snapshot,path,force=args.force)
    except FileExistsError:
        parser.error(f"{path} exists, the corpus is already frozen; use --force to replace it")
    print(f"Froze {snapshot['count']} files in {path}")
    print(f"digest {snapshot['digest']}")

def run_verify(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    path=Path(config.ingest.snapshot)
    if not path.is_file():
        parser.error(f"No snapshot in {path}, run freeze first")
    try:
        snapshot=read_snapshot(path)
    except ValueError as e:
        parser.error(str(e))
    diff=compare_snapshot(snapshot,scan(config.corpus).files)
    if diff.ok:
        print(f"Same as the snapshot: {snapshot['count']} files, digest {snapshot['digest']}")
        return
    print(f"Changed since the snapshot ({snapshot['count']} files, digest {snapshot['digest']}):")
    print(f"added {len(diff.added)}, removed {len(diff.removed)}, changed {len(diff.changed)}")
    if args.list:
        for kind,keys in (("added",diff.added),("removed",diff.removed),("changed",diff.changed)):
            for root_id,rel in keys:
                print(f"{kind}: {root_id}/{rel}")
    sys.exit(1)

def run_scan(args:argparse.Namespace)->None:
    roots=[]
    for r in args.roots:
        roots.append(r.expanduser().resolve())
    config=CorpusConfig(roots=roots,max_file_size_mb=args.max_mb)
    result=scan(config)
    print(f"Scanned {len(roots)} roots")
    print()
    print_results(result)

def run_ingest(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.ingest.cache import drop_cached,open_cache,load_manifest,save_manifest#slow imports, so only when needed
    from rag_fs.ingest.pipeline import read_files
    config=load_config(args.config)
    if not config.corpus.roots:
        parser.error("The config has no corpus roots")
    db=open_cache(Path(config.ingest.cache))
    if args.rebuild is not None:#if we have rebuild command
        if args.rebuild:
            exts=[]
            for text in args.rebuild:
                exts.append(ext_of(text))
            drop_cached(db,exts)
        else:#without extensions we rebuild everything
            drop_cached(db,None)
    result=scan(config.corpus,load_manifest(db))
    save_manifest(db,result.files)
    inner_ignored=[]#ignored inside archives
    docs=read_files(result.files,config.corpus,config.ocr,db,config.ingest.workers,show_progress,inner_ignored)
    print(file=sys.stderr)#ends the progress line
    out=Path(config.ingest.documents)
    out.parent.mkdir(parents=True,exist_ok=True)
    save_jsonl(docs,out)
    print_summary(docs,ScannerResult(result.files,result.ignored+inner_ignored))

def run_chunk(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.ingest.chunker import chunk_doc,length_stats
    config=load_config(args.config)
    if args.sample is not None:
        if args.sample<1:
            parser.error("Sample should be at least 1")
    documents=Path(config.ingest.documents)
    if not documents.is_file():
        parser.error("No parsed texts, run ingestion first")
    docs=load_jsonl(Document,documents)
    chunks=[]
    for doc in docs:#for each parsed file we chunk it
        chunks.extend(chunk_doc(doc,config.chunking))
    out=Path(config.chunking.chunks_dir)#the folder where we save the chunks
    out.mkdir(parents=True,exist_ok=True)
    name=f"chunks-{config.chunking.strategy}"#different name for different strategies
    save_jsonl(chunks,out/f"{name}.jsonl")
    by_type={}
    for chunk in chunks:
        kind=chunk.content_type
        if kind not in by_type:
            by_type[kind]=[]
        by_type[kind].append(chunk)
    stats={
        "strategy": config.chunking.strategy,
        "settings": {"narrative_words": config.chunking.narrative_words, "overlap": config.chunking.overlap, "tabular_rows": config.chunking.tabular_rows},
        "documents": len(docs),
        "all": length_stats(chunks),
        "by_type": {},
    }
    for kind in sorted(by_type):
        stats["by_type"][kind]=length_stats(by_type[kind])
    (out/f"{name}.stats.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Chunks {len(chunks)} from {len(docs)} documents ({config.chunking.strategy})")
    print()
    for kind in sorted(by_type):
        print(stats_line(kind,stats["by_type"][kind]))
    print(stats_line("all",stats["all"]))
    if args.sample is not None:
        print_sample(by_type,args.sample,config.seed)

def vectors_path_helper(config:Config):
    return Path(config.index.folder)/f"vectors-{config.chunking.strategy}.pkl"#different path for each strategy

def find_paths(config:Config,parser:argparse.ArgumentParser)->tuple[Path,Path]:
    strategy=config.chunking.strategy#each strategy has its own files
    chunks_path=Path(config.chunking.chunks_dir)/f"chunks-{strategy}.jsonl"
    index_path=Path(config.index.folder)/f"index-{strategy}.pkl"
    if not chunks_path.is_file():
        parser.error("no chunks, run chunk first")
    return chunks_path,index_path

def run_index(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    chunks_path,index_path=find_paths(config,parser)
    start=time.perf_counter()
    source=file_sha256(chunks_path)#so later we know if the chunks changed
    chunks=load_jsonl(Chunk,chunks_path)
    index=SearchIndex.build(chunks,workers=config.ingest.workers)
    index.save(index_path,source)
    seconds=time.perf_counter()-start
    words=len(index.keyword.vocabulary)
    print(f"Indexed {len(chunks)} chunks, {words} words ({config.chunking.strategy}) in {seconds:.1f} s")

def run_embed(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.index.embedder import Embedder,ModelNotDownloaded
    from rag_fs.index.vector_cache import VectorCache,embed_all,signature
    from rag_fs.index.vectors import VectorIndex

    config=load_config(args.config)
    chunks_path,_=find_paths(config,parser)
    vectors_path=vectors_path_helper(config)
    start=time.perf_counter()
    source=file_sha256(chunks_path)
    chunks=load_jsonl(Chunk,chunks_path)
    try:
        embedder=Embedder(config.models)
    except ModelNotDownloaded as e:
        parser.error(f"the model {e.model} is not downloaded")
    cache=VectorCache(Path(config.index.vector_cache))
    try:
        before=len(cache)
        vectors=embed_all(embedder,cache,[chunk.index_text for chunk in chunks],progress=show_embed_progress)
        new=len(cache)-before
    finally:
        cache.close()
    print(file=sys.stderr)
    index=VectorIndex.build(chunks,vectors)
    index.save(vectors_path,source,signature(embedder.profile))
    seconds=time.perf_counter()-start
    print(f"Embedded {len(chunks)} chunks, {new} new, with {embedder.profile.name} ({config.chunking.strategy}) in {seconds:.1f} s")

def show_embed_progress(done:int,total:int)->None:
    print(f"\r\033[Kembedded {done}/{total} chunks",end="",file=sys.stderr,flush=True)

def run_search(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    question=" ".join(" ".join(args.question).split())#cleans up the question
    if args.question and not question:
        parser.error("give a question")
    if args.n is not None:
        top_k=args.n
        if top_k<1:
            parser.error("-n should be at least 1")
    else:
        top_k=config.retrieval.top_k
        if type(top_k) is not int or top_k<1:
            parser.error("retrieval.top_k in yaml should be a whole number, at least 1")
    start=time.perf_counter()
    retriever,mode,chunks=load_search(config,parser,top_k,args.mode,args.rerank,args.text)
    texts={}
    for chunk_id,chunk in chunks.items():
        texts[chunk_id]=chunk.index_text
    seconds=time.perf_counter()-start
    if args.text:
        shown=texts
    else:#texts are only needed for reranking so no printing
        shown={}
    print(f"load {seconds*1000:.0f} ms")
    if question:#one question and we stop
        answer(retriever,mode,question,shown,config.index.query_log)
        return
    print("ctrl+d to stop")
    try:
        while True:#stays loaded for all
            question=" ".join(input("> ").split())
            if question:
                answer(retriever,mode,question,shown,config.index.query_log)
    except (EOFError,KeyboardInterrupt):
        print()

def load_search(config:Config,parser:argparse.ArgumentParser,top_k:int,mode:str|None,rerank:bool|None,need_chunks:bool):
    from dataclasses import replace
    from rag_fs.retrieve.retriever import MODES,Retriever

    if mode is None:#without the flag, the yaml decides
        mode=config.retrieval.retriever
    if rerank is None:
        rerank=config.retrieval.rerank
    if mode not in MODES:
        parser.error(f"unknown mode {mode} in retrieval.retriever, use one of {', '.join(MODES)}")
    chunks_path,index_path=find_paths(config,parser)
    vectors_path=vectors_path_helper(config)
    if mode!="bm25" and not vectors_path.is_file():#cant find vectors so we error before loading to save time
        parser.error(f"file {vectors_path} cannot be found, try run embed first")
    source=file_sha256(chunks_path)
    try:
        index=SearchIndex.load(index_path,source)
    except (FileNotFoundError,ValueError) as e:
        parser.error(str(e))
    vectors,embedder=None,None#bm25 dont need them
    if mode!="bm25":
        vectors,embedder=load_dense(config,parser,vectors_path,source)#load only if needed
    retrieval=replace(config.retrieval,pool_size=max(config.retrieval.pool_size,top_k),top_k=top_k,rerank=rerank)
    reranker=None
    if rerank:
        reranker=load_reranker(config,parser)
    chunks={}
    texts={}
    if need_chunks or rerank:#rerank needs the texts
        for chunk in load_jsonl(Chunk,chunks_path):
            chunks[chunk.chunk_id]=chunk
            texts[chunk.chunk_id]=chunk.index_text#we make a dict with the text related to the chunk
    retriever=Retriever(retrieval,index,vectors,embedder,reranker,texts)
    return retriever,mode,chunks

def run_ask(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    question=" ".join(" ".join(args.question).split())
    if args.question and not question:
        parser.error("give a question")
    documents=Path(config.ingest.documents)
    if not documents.is_file():
        parser.error("no parsed text, run ingest first")
    files={}
    modified={}
    for doc in load_jsonl(Document,documents):
        files[doc.file_path]=doc.raw_text
        modified[doc.file_path]=doc.last_modified
    retriever,mode,chunks=load_search(config,parser,config.retrieval.top_k,None,None,True)
    from rag_fs.generate.memory import Memory
    memory=Memory(config.context.history,config.context.history_chars)
    if config.llm.provider=="none":
        print("there is no llm in the config, so only the sources are shown (see llm in configs/example.yaml)",file=sys.stderr)
    if question:#single question
        answer_question(retriever,mode,question,chunks,files,modified,config,parser,memory)
        return
    print("ctrl+d to stop, /clear to start a new conversation")
    try:
        while True:#many questions
            question=" ".join(input("> ").split())
            if question=="/clear":
                memory.clear()
                print("the conversation was forgotten")
            elif question:
                answer_question(retriever,mode,question,chunks,files,modified,config,parser,memory)
    except (EOFError,KeyboardInterrupt):
        print()

def run_label(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.eval.label import check_queries,load_queries,save_queries,split_topics
    from rag_fs.eval.label_cli import label_questions,print_queries
    config=load_config(args.config)
    path=Path(config.eval.queries)
    queries=load_queries(path)
    if args.list:
        print_queries(queries)
        return
    if args.split:
        if not queries:
            parser.error(f"no questions in {path}")
        split_topics(queries,config.seed)
        save_queries(queries,path)
        for name in ("dev","test"):
            part=[query for query in queries if query.split==name]
            print(f"{name}: {len({query.topic_id for query in part})} topics, {len(part)} questions")
        return
    if args.delete is not None:
        left=[query for query in queries if query.qid!=args.delete]
        if len(left)==len(queries):
            parser.error(f"no question {args.delete} in {path}")
        save_queries(left,path)
        for query in queries:
            if query.qid==args.delete:
                print(f"deleted {query.qid}: {query.text}")
        return
    documents=Path(config.ingest.documents)
    if not documents.is_file():
        parser.error("no parsed text, run ingest first")
    docs=load_jsonl(Document,documents)
    if args.check:
        problems=check_queries(queries,docs)
        for problem in problems:
            print(problem)
        print(f"{len(queries)} questions, {len(problems)} problems")
        if problems:
            sys.exit(1)
        return
    label_questions(docs,path,args.author)

def load_questions(config:Config,split:str,parser:argparse.ArgumentParser):
    from rag_fs.eval.label import check_queries,load_queries

    queries_path=Path(config.eval.queries)
    queries=load_queries(queries_path)
    if not queries:
        parser.error(f"no questions in {queries_path}, write some with label")
    no_split=[query.qid for query in queries if not query.split]
    if no_split:
        parser.error(f"{', '.join(no_split)} not in dev or test yet, run label with --split")
    documents=Path(config.ingest.documents)
    if not documents.is_file():
        parser.error("no parsed text, run ingest first")
    docs=load_jsonl(Document,documents)
    problems=check_queries(queries,docs)
    if problems:
        parser.error("the questions have problems:\n"+"\n".join(problems))
    queries=[query for query in queries if query.split==split]
    if not queries:
        parser.error(f"no {split} questions in {queries_path}")
    return queries,docs

def run_eval(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from dataclasses import replace
    from datetime import datetime
    from rag_fs.eval.rows import K
    from rag_fs.eval.run import evaluate,print_summary,right_chunks,run_files,save_run
    from rag_fs.retrieve.retriever import MODES,Retriever

    config=load_config(args.config)
    strategy=config.chunking.strategy
    top_k=config.retrieval.top_k
    if type(top_k) is not int or top_k<K:
        parser.error(f"retrieval.top_k in yaml should be a whole number, at least {K}, because the metrics look at the first {K}")
    name=args.name
    if name is None:
        name=f"{args.split}-{strategy}-{datetime.now():%Y-%m-%d-%H%M%S}"
    if not name.strip() or name in (".","..") or Path(name).name!=name:
        parser.error("--name should be a name and not a path")
    for path in run_files(config.eval.results,name):
        if path.exists():
            parser.error(f"{path} exists, use another --name")
    queries_path=Path(config.eval.queries)
    queries,docs=load_questions(config,args.split,parser)
    modes=[args.mode] if args.mode else MODES
    reranks=[False,True] if args.rerank is None else [args.rerank]
    retriever,_,chunks=load_search(config,parser,top_k,modes[-1],reranks[-1],True)
    try:
        right=right_chunks(queries,list(chunks.values()),docs)
    except ValueError as e:
        parser.error(str(e))
    plain=Retriever(replace(retriever.config,rerank=False),retriever.index,retriever.vectors,retriever.embedder)
    searches=[]
    for mode in modes:
        for rerank in reranks:
            searches.append((mode,retriever if rerank else plain))
    length=sum(len(chunk.text) for chunk in chunks.values())/len(chunks)
    about=f"{len(queries)} question{'' if len(queries)==1 else 's'}, {len(chunks)} chunks ({strategy}, {length:.0f} characters on average)"
    print(f"{args.split}: {about}")
    if args.split=="test":
        print("the test questions are for the final numbers: run them once, after the settings are chosen")
    rows=evaluate(queries,right,searches,strategy,progress=show_eval_progress)
    print(file=sys.stderr)
    chunks_path,_=find_paths(config,parser)
    notes=[f"alfa eval, {datetime.now():%Y-%m-%d %H:%M}",f"split {args.split}, {about}",
        f"sha256 of the questions {file_sha256(queries_path)}",f"sha256 of the chunks {file_sha256(chunks_path)}"]
    path=save_run(rows,config,config.eval.results,name,notes)
    print_summary(rows,retriever.config.pool_size)
    print()
    print(f"saved in {path}")

def run_tune(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from datetime import datetime
    from rag_fs.eval.run import save_run
    from rag_fs.eval.tune import SETTINGS,print_tuning,tune,variants
    from rag_fs.index.vector_cache import VectorCache
    from rag_fs.retrieve.retriever import MODES

    config=load_config(args.config)
    try:
        found=variants(config,{name:getattr(args,name) for name in SETTINGS})
    except ValueError as e:
        parser.error(str(e))
    if len(found)==1:
        parser.error("nothing to try, give values that are not in the yaml, for example --pool-size 20 50")
    queries,docs=load_questions(config,"dev",parser)
    modes=[args.mode] if args.mode else MODES
    reranks=[False,True] if args.rerank is None else [args.rerank]
    embedder,reranker,cache=None,None,None
    if list(modes)!=["bm25"]:
        embedder=load_embedder(config,parser)
        cache=VectorCache(Path(config.index.vector_cache))
    if True in reranks:
        reranker=load_reranker(config,parser)
    try:
        rows=tune(found,queries,docs,modes,reranks,embedder,reranker,cache,show_tune_progress,show_embed_progress)
    except ValueError as e:
        parser.error(str(e))
    finally:
        if cache is not None:
            cache.close()
    print(file=sys.stderr)
    now=datetime.now()
    notes=[f"alfa tune, {now:%Y-%m-%d %H:%M}","tried "+", ".join(name for name,_ in found),f"sha256 of the questions {file_sha256(Path(config.eval.queries))}"]
    path=save_run(rows,config,config.eval.results,f"tune-{now:%Y-%m-%d-%H%M%S}",notes)
    print_tuning(rows)
    print()
    print(f"saved in {path}")

def show_tune_progress(done:int,total:int)->None:
    print(f"\r\033[Ktried {done}/{total} settings",end="",file=sys.stderr,flush=True)

def run_compare(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.eval.compare import COLUMNS,METRICS,print_comparison
    from rag_fs.eval.stats import load_rows

    if not args.results.is_file():
        parser.error(f"no file {args.results}")
    needed={"qid","topic_id","mode","rerank",*COLUMNS.values(),*(column for column,_,_ in METRICS.values())}
    try:
        rows=load_rows(args.results)
    except (ValueError,TypeError):#empty or failed to load
        rows=[]
    if not rows or not needed<=set(rows[0]):
        parser.error(f"{args.results} is not a csv with results of alfa eval")
    try:
        print_comparison(rows,args.metric,COLUMNS[args.by])
    except ValueError as e:
        parser.error(str(e))

def show_eval_progress(done:int,total:int)->None:
    print(f"\r\033[Ksearched {done}/{total} questions",end="",file=sys.stderr,flush=True)

def answer_question(retriever,mode:str,question:str,chunks:dict[str,Chunk],files:dict[Path,str],modified:dict[Path,float],config:Config,parser:argparse.ArgumentParser,memory)->None:
    from rag_fs.generate.citations import check_citations
    from rag_fs.generate.context import build_sources
    from rag_fs.generate.llm import LLMError,ask
    from rag_fs.generate.prompt import build_messages
    from rag_fs.index.greeklish import general_words,greek_sentence

    result=retriever.search(memory.search_text(question),mode)#with the questions before, for "and where?"
    log_question(question,config.index.query_log)#what the user wrote
    try:
        sources=build_sources(result.final,chunks,files,config.context,modified)
    except ValueError as e:
        parser.error(str(e))
    asked=question
    if config.llm.provider!="none":
        asked=greek_sentence(question,retriever.index.lookup,general_words())
    if not sources:
        print("No results")
        memory.remember(asked,"")
        return
    citations=None
    pieces=[]
    if config.llm.provider!="none":
        start=time.perf_counter()
        try:
            for piece in ask(build_messages(asked,sources,memory.past),config.llm):
                print(piece,end="",flush=True)#piece by piece
                pieces.append(piece)
            citations=check_citations("".join(pieces),[source.number for source in sources])
        except LLMError as e:
            print(f"\nllm error: {e}",file=sys.stderr)
        print()
        print()
        seconds=time.perf_counter()-start
    memory.remember(asked,"".join(pieces) if citations is not None else "")#a failed answer is not remembered
    print("Sources:")
    for source in sources:
        line=f"[{source.number}] {source.file_path.as_posix()}"
        if citations is not None and source.number not in citations.cited:
            line+="  (not cited)"
        print(line)
    if citations is not None and citations.unknown:
        numbers=" ".join(f"[{number}]" for number in citations.unknown)
        print(f"warning: the answer cites {numbers}, but there is no such source")
    times=f"search {result.timings['total']:.0f} ms"
    if config.llm.provider!="none":
        times+=f", answer {seconds:.1f} s"
    print(times)
    if asked!=question:
        print(f"greek: {asked}")
    print()

def load_reranker(config,parser):
    from rag_fs.retrieve.rerank import Reranker
    from rag_fs.index.embedder import ModelNotDownloaded

    try:
        return Reranker(config.models)
    except ModelNotDownloaded as e:
        parser.error(f"{e}. No reranker model was found, download it or use --no-rerank to disable it")
    except ValueError as e:
        parser.error(str(e))

def load_embedder(config:Config,parser:argparse.ArgumentParser):
    from rag_fs.index.embedder import Embedder,ModelNotDownloaded

    try:
        return Embedder(config.models)#loads the dense model
    except ModelNotDownloaded as e:
        parser.error(str(e))

def load_dense(config,parser,vectors_file,source):#loads vectors and models
    from rag_fs.index.vector_cache import signature
    from rag_fs.index.vectors import VectorIndex

    embedder=load_embedder(config,parser)
    try:
        vectors=VectorIndex.load(vectors_file,source,signature(embedder.profile))#loads the vectors
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))
    return vectors,embedder

def answer(retriever,mode:str,question:str,texts:dict[str,str],query_log:str)->None:
    from rag_fs.retrieve.retriever import rank_files

    result=retriever.search(question,mode)
    log_question(question,query_log)#for testing dont forget to stop writing on final product
    if not result.final:
        print("No results")
    for place,hit in enumerate(result.final,start=1):
        notes=[]
        if mode=="hybrid":
            line=f"{place}. {hit.score:.4f} {hit.chunk_id}"
            notes.append(f"B{hit.bm25_rank or '-'} D{hit.dense_rank or '-'}")
        else:
            line=f"{place}. {hit.score:.3f} {hit.chunk_id}"
        if hit.rerank_score is not None:
            notes.append(f"R{hit.rerank_score:.2f}")
        if notes:
            line+=f"  [{' '.join(notes)}]"
        print(line)
        if texts:
            print(texts[hit.chunk_id])
            print()
    if result.final:
        print("files: "+", ".join(path.as_posix() for path in rank_files(result.final)))
    stages=", ".join(f"{name} {ms:.1f}" for name,ms in result.timings.items() if name!="total")
    print(f"search {result.timings['total']:.1f} ms ({stages})")

def log_question(question:str,path:str)->None:
    if not path:#no log
        return
    out=Path(path).expanduser()
    out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,"a",encoding="utf-8") as f:
        f.write(question+"\n")

def stats_line(name:str,stats:dict)->str:
    words=stats["words"]
    chars=stats["chars"]
    return (f"{name}: {stats['chunks']} chunks, {stats['empty']} empty, "
            f"words {words['mean']:.1f}/{words['median']:.1f}/{words['p90']}, chars {chars['mean']:.1f}/{chars['median']:.1f}/{chars['p90']}")
    
def print_sample(by_type:dict[str,list[Chunk]],sample:int,seed:int)->None:
    for kind in sorted(by_type):
        not_empty=[]
        for c in by_type[kind]:
            if c.text:#only chunks with text, the empty ones have nothing to check
                not_empty.append(c)
        if not not_empty:#none of this type
            continue
        winner=random.Random(seed).sample(not_empty,min(sample,len(not_empty)))
        print()
        print(f"=== {kind}: {len(winner)} of {len(not_empty)} ===")
        for c in winner:
            print_chunk(c)

def print_chunks(doc:Document,chunking:ChunkingConfig)->None:
    from rag_fs.ingest.chunker import chunk_doc
    chunks=chunk_doc(doc,chunking)
    print(f"{doc.file_path}    ({doc.root_id})")
    print()
    print(f"chunks {len(chunks)} ({chunking.strategy})")
    print()
    for c in chunks:
        print_chunk(c)

def print_chunk(chunk:Chunk)->None:
    print(f"--- {chunk.chunk_id}")
    print(chunk.index_text)
    print()            

def ext_of(text:str)->str:
    text=text.lower()
    if not text.startswith("."):
        text="."+text
    return text

def show_progress(done:int,total:int,where:str="")->None:#where: the archive whose files are read, empty for the corpus
    inside=f" in {where}" if where else ""
    print(f"\r\033[Kread {done}/{total} files{inside}",end="",file=sys.stderr,flush=True)

def print_summary(docs:list[Document],result:ScannerResult)->None:
    statuses=Counter()
    by_ext={}
    for doc in docs:
        statuses[doc.parse_status]+=1
        ext=doc.ext or "(none)"
        if ext not in by_ext:
            by_ext[ext]=Counter()
        by_ext[ext][doc.parse_status]+=1
    print(f"Documents {len(docs)}")
    for status in STATUSES:
        if statuses[status]>0:
            print(f"{status} {statuses[status]}")
    print()
    for ext,counts in sorted(by_ext.items(),key=lambda item: -sum(item[1].values())):#most documents first
        parts=[]
        for status in STATUSES:
            if counts[status]>0:
                parts.append(f"{status} {counts[status]}")
        print(ext+" "+", ".join(parts))
    print()
    print(f"Ignored {len(result.ignored)}")
    for reason,count in count_ignored_by_reason(result).most_common():
        print(f"{reason} {count}")

def print_results(result: ScannerResult):
    total_bytes=0
    for f in result.files:
        total_bytes+=f.size
    print(f"Found {len(result.files)} files ({human_readable_bytes(total_bytes)})")
    file_count=count_by_extension(result)
    for file_type,count in file_count.most_common():
        print(f"{file_type} \t {count}")
    print()
    print(f"Ignored files {len(result.ignored)}")
    ignore_count=count_ignored_by_reason(result)
    for reason,count in ignore_count.most_common():
        print(f"{reason} \t {count}")

def count_by_extension(result: ScannerResult)->Counter:
    file_count=Counter()
    for file in result.files:
        file_type=file.rel_path.suffix.lower()
        if file_type=="":
            file_type="(none)"
        file_count[file_type]+=1
    return file_count

def count_ignored_by_reason(result: ScannerResult)->Counter:
    ignore_count=Counter()
    for file in result.ignored:
        ignore_count[file[1]]+=1
    return ignore_count

def human_readable_bytes(size: int)->str:
    num=size
    unit=["B","KB","MB","GB","TB"]
    loop_count=0
    while num>=1024 and loop_count<len(unit)-1:
        num/=1024
        loop_count+=1
    return f"{num:.1f} {unit[loop_count]}"

if __name__ == "__main__":
    main()