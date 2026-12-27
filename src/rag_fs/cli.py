import argparse
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from yaml import YAMLError
from rag_fs.config import MODES,ChunkingConfig,Config,CorpusConfig,load_config
from rag_fs.eval.rows import GROUPS,K,METRICS
from rag_fs.index.store import SearchIndex
from rag_fs.ingest.file_scanner import ScannerResult,file_sha256,scan
from rag_fs.ingest.snapshot import build_snapshot,compare_snapshot,read_snapshot,write_snapshot
from rag_fs.logs import end_progress,progress,show_warnings
from rag_fs.models import STATUSES,Chunk,Document,RetrievalResult,UserError,safe_path,save_jsonl
from rag_fs.retrieve.retriever import rank_files
from rag_fs.saved import check_chunks,chunks_path,index_path,load_chunks,load_documents,load_reranker,load_search,log_question,sizes,vectors_path

if TYPE_CHECKING:
    from rag_fs.generate.answer import Answer

def main(argv:list[str]|None=None):
    show_warnings()
    parser=build_parser()
    args=parser.parse_args(argv)
    try:
        if "config" in args:
            args.config=read_config(args.config)
        args.run(args)
    except UserError as e:
        parser.error(str(e))

def read_config(path:Path)->Config:
    try:
        return load_config(path)
    except (OSError,ValueError,TypeError,YAMLError) as e:
        raise UserError(f"cannot use {path}: {e}") from e

def build_parser()->argparse.ArgumentParser:
    parser=argparse.ArgumentParser(description="ALFA: Ask Local Files Anything")
    commands=parser.add_subparsers(dest="command",required=True)

    def add(name:str,run,text:str,config:bool=True)->argparse.ArgumentParser:
        cmd=commands.add_parser(name,help=text)
        cmd.set_defaults(run=run)
        if config:
            cmd.add_argument("config",type=Path)
        return cmd

    scan_cmd=add("scan",run_scan,"report what the file scanner finds",config=False)
    scan_cmd.add_argument("roots",nargs="+",type=Path)
    scan_cmd.add_argument("--max-mb",type=int,default=CorpusConfig.max_file_size_mb)
    ingest_cmd=add("ingest",run_ingest,"read the corpus into documents")
    ingest_cmd.add_argument("--rebuild",nargs="*",metavar="EXT",help="read these extensions again, or everything without any")
    show_cmd=add("show",run_show,"show the parsed text")
    show_cmd.add_argument("file",nargs="?",default=None)
    show_cmd.add_argument("--status",choices=STATUSES)
    show_cmd.add_argument("--quality",action="store_true",default=False)
    show_cmd.add_argument("--chunks",action="store_true",default=False)
    chunk_cmd=add("chunk",run_chunk,"chunks the parsed data")
    chunk_cmd.add_argument("--sample",type=int,metavar="N",help="returns samples of the chunking")
    freeze_cmd=add("freeze",run_freeze,"save the list of corpus files and their hashes")
    freeze_cmd.add_argument("--force",action="store_true",default=False,help="replace a snapshot that exists")
    verify_cmd=add("verify",run_verify,"check the corpus against the snapshot")
    verify_cmd.add_argument("--list",action="store_true",default=False,help="also print which files changed")
    add("index",run_index,"build the search index from the chunks")
    add("embed",run_embed,"make the vectors of the chunks for the dense search")
    add("sizes",run_sizes,"show how big the saved files are")
    search_cmd=add("search",run_search,"find the chunks that match a question")
    search_cmd.add_argument("question",nargs="*")
    search_cmd.add_argument("-n",type=int,default=None,help="how many results, without it top_k of the yaml")
    search_cmd.add_argument("--text",action="store_true",default=False,help="also print the text of each result")
    search_cmd.add_argument("--mode",choices=MODES,default=None,help="without it, the retriever of the yaml")
    search_cmd.add_argument("--rerank",action=argparse.BooleanOptionalAction,default=None,help="if the answer will use reranking or no, None will use the yaml")
    ask_cmd=add("ask",run_ask,"answer a question from your files, with the sources")
    ask_cmd.add_argument("question",nargs="*")
    label_cmd=add("label",run_label,"write questions with their answers, for the evaluation")
    label_cmd.add_argument("--author",default=None,help="who writes the questions, without it you are asked")
    label_other=label_cmd.add_mutually_exclusive_group()
    label_other.add_argument("--list",action="store_true",default=False,help="print the questions and how many of each kind")
    label_other.add_argument("--check",action="store_true",default=False,help="check that every answer is still in its place")
    label_other.add_argument("--split",action="store_true",default=False,help="put every topic in dev (to choose the settings) or test (for the final numbers)")
    label_other.add_argument("--delete",metavar="ID",default=None,help="delete a question, for example q012")
    eval_cmd=add("eval",run_eval,"search the questions of label in every way (without --mode also with grep) and measure how often the answer is found")
    eval_cmd.add_argument("--split",choices=["dev","test"],default="dev",help="dev to choose the settings, test only once for the final numbers")
    add_ways(eval_cmd)
    eval_cmd.add_argument("--name",default=None,help="name of the files with the results, without it the split and the time")
    tune_cmd=add("tune",run_tune,"try other settings on the dev questions, one change at a time, to choose the best")
    tune_cmd.add_argument("--pool-size",type=int,nargs="+",metavar="N",help="values to try, for example 20 50")
    tune_cmd.add_argument("--rrf-k",type=int,nargs="+",metavar="N")
    tune_cmd.add_argument("--narrative-words",type=int,nargs="+",metavar="N",help="needs new chunks and new vectors, so it is slow")
    tune_cmd.add_argument("--overlap",type=float,nargs="+",metavar="X",help="also slow")
    tune_cmd.add_argument("--tabular-rows",type=int,nargs="+",metavar="N",help="also slow")
    add_ways(tune_cmd)
    compare_cmd=add("compare",run_compare,"read the results of eval and show which way of searching is better",config=False)
    compare_cmd.add_argument("results",type=Path,help="the csv that eval saved")
    compare_cmd.add_argument("--base",type=Path,default=None,help="an older csv of eval, to see what changed since then")
    compare_cmd.add_argument("--metric",choices=list(METRICS),default="mrr",help="without it, mrr")
    compare_cmd.add_argument("--by",choices=list(GROUPS),default="type",help="how to group the questions, without it by type")
    failures_cmd=add("failures",run_failures,"read the results of eval and show where the right text was lost",config=False)
    failures_cmd.add_argument("results",type=Path,help="the csv that eval saved")
    failures_cmd.add_argument("--by",choices=list(GROUPS),default="type",help="how to group the questions, without it by type")
    failures_cmd.add_argument("--list",action="store_true",default=False,help="also print which questions failed")
    times_cmd=add("times",run_times,"read the results of eval and show how long every stage of the search takes",config=False)
    times_cmd.add_argument("results",type=Path,help="the csv that eval saved")
    return parser

def add_ways(cmd:argparse.ArgumentParser)->None:
    cmd.add_argument("--mode",choices=MODES,default=None,help="without it, all three")
    cmd.add_argument("--rerank",action=argparse.BooleanOptionalAction,default=None,help="without it, both with and without the reranker")

def asked_ways(args:argparse.Namespace)->tuple[list[str],list[bool]]:
    return [args.mode] if args.mode else list(MODES),[False,True] if args.rerank is None else [args.rerank]

def run_show(args:argparse.Namespace)->None:
    from rag_fs.ingest.quality import quality_reasons

    if sum([args.file is not None,args.status is not None,args.quality])!=1:
        raise UserError("Wrong number of arguments give one of: a file, --status, --quality")
    if args.chunks and args.file is None:
        raise UserError("--chunks needs a file")
    docs=load_documents(args.config)
    if args.status is not None:
        for path in sorted(str(doc.file_path) for doc in docs if doc.parse_status==args.status):#all with the status asked
            print(path)
    elif args.quality:
        for doc in sorted(docs,key=lambda d: str(d.file_path)):
            reasons=quality_reasons(doc)
            if reasons:
                print(f"{doc.file_path}: {', '.join(reasons)}")
    else:
        found=[doc for doc in docs if args.file in (str(doc.file_path),doc.file_path.name)]
        if not found:
            raise UserError(f"No {args.file} was found in the parsed files")
        for doc in found:
            if args.chunks:
                print_chunks(doc,args.config.chunking)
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

def run_freeze(args:argparse.Namespace)->None:
    if not args.config.corpus.roots:
        raise UserError("The config has no corpus roots")
    snapshot=build_snapshot(scan(args.config.corpus).files)
    path=Path(args.config.ingest.snapshot)
    write_snapshot(snapshot,path,force=args.force)
    print(f"Froze {snapshot['count']} files in {path}")
    print(f"digest {snapshot['digest']}")

def run_verify(args:argparse.Namespace)->None:
    config=args.config
    path=Path(config.ingest.snapshot)
    if not path.is_file():
        raise UserError(f"no snapshot in {path}, run freeze first")
    snapshot=read_snapshot(path)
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
    roots=[root.expanduser().resolve() for root in args.roots]
    result=scan(CorpusConfig(roots=roots,max_file_size_mb=args.max_mb))
    print(f"Scanned {len(roots)} roots")
    print()
    print_results(result)

def run_ingest(args:argparse.Namespace)->None:
    from rag_fs.ingest.cache import drop_cached,open_cache,load_manifest,save_manifest#slow imports, so only when needed
    from rag_fs.ingest.pipeline import read_files

    config=args.config
    if not config.corpus.roots:
        raise UserError("The config has no corpus roots")
    start=time.perf_counter()
    db=open_cache(Path(config.ingest.cache))
    if args.rebuild is not None:#if we have rebuild command
        drop_cached(db,[ext_of(text) for text in args.rebuild] or None)#without extensions we rebuild everything
    result=scan(config.corpus,load_manifest(db))
    save_manifest(db,result.files)
    inner_ignored=[]#ignored inside archives
    docs=read_files(result.files,config.corpus,config.ocr,db,config.ingest.workers,progress("read","files"),inner_ignored)
    end_progress()
    save_jsonl(docs,config.ingest.documents)
    seconds=time.perf_counter()-start
    print_summary(docs,ScannerResult(result.files,result.ignored+inner_ignored))
    print(f"took {seconds:.1f} s")

def run_chunk(args:argparse.Namespace)->None:
    from rag_fs.ingest.chunker import by_type,chunk_doc,chunk_stats

    config=args.config
    if args.sample is not None and args.sample<1:
        raise UserError("Sample should be at least 1")
    start=time.perf_counter()
    docs=load_documents(config)
    chunks=[chunk for doc in docs for chunk in chunk_doc(doc,config.chunking)]#for each parsed file we chunk it
    out=chunks_path(config)
    save_jsonl(chunks,out)
    seconds=time.perf_counter()-start
    stats=chunk_stats(chunks,len(docs),config.chunking)
    with safe_path(out.with_suffix(".stats.json")) as temp:
        temp.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Chunks {len(chunks)} from {len(docs)} documents ({config.chunking.strategy}) in {seconds:.1f} s")
    print()
    for kind,numbers in stats["by_type"].items():
        print(stats_line(kind,numbers))
    print(stats_line("all",stats["all"]))
    if args.sample is not None:
        print_sample(by_type(chunks),args.sample,config.seed)

def run_index(args:argparse.Namespace)->None:
    config=args.config
    chunks_file=check_chunks(config)
    start=time.perf_counter()
    source=file_sha256(chunks_file)#so later we know if the chunks changed
    chunks=load_chunks(config)
    index=SearchIndex.build(chunks,workers=config.ingest.workers)
    index.save(index_path(config),source)
    seconds=time.perf_counter()-start
    words=len(index.keyword.vocabulary)
    print(f"Indexed {len(chunks)} chunks, {words} words ({config.chunking.strategy}) in {seconds:.1f} s")

def run_embed(args:argparse.Namespace)->None:
    from rag_fs.index.embedder import Embedder
    from rag_fs.index.vector_cache import VectorCache,embed_all,signature
    from rag_fs.index.vectors import VectorIndex

    config=args.config
    chunks_file=check_chunks(config)
    start=time.perf_counter()
    source=file_sha256(chunks_file)
    chunks=load_chunks(config)
    embedder=Embedder(config.models)
    cache=VectorCache(Path(config.index.vector_cache))
    try:
        before=len(cache)
        vectors=embed_all(embedder,cache,[chunk.index_text for chunk in chunks],progress=progress("embedded","chunks"))
        new=len(cache)-before
    finally:
        cache.close()
    end_progress()
    index=VectorIndex.build(chunks,vectors)
    index.save(vectors_path(config),source,signature(embedder.profile))
    seconds=time.perf_counter()-start
    print(f"Embedded {len(chunks)} chunks, {new} new, with {embedder.profile.name} ({config.chunking.strategy}) in {seconds:.1f} s")

def read_question(args:argparse.Namespace)->str:
    question=" ".join(" ".join(args.question).split())#cleans up the question
    if args.question and not question:
        raise UserError("give a question")
    return question

def ask_many(answer)->None:
    try:
        while True:#stays loaded for all
            question=" ".join(input("> ").split())
            if question:
                answer(question)
    except (EOFError,KeyboardInterrupt):
        print()

def run_search(args:argparse.Namespace)->None:
    config=args.config
    question=read_question(args)
    if args.n is not None and args.n<1:
        raise UserError("-n should be at least 1")
    start=time.perf_counter()
    retriever,mode,chunks=load_search(config,args.n or config.retrieval.top_k,args.mode,args.rerank,args.text)
    texts={chunk_id:chunk.index_text for chunk_id,chunk in chunks.items()} if args.text else {}
    print(f"load {(time.perf_counter()-start)*1000:.0f} ms")

    def answer(question:str)->None:
        result=retriever.search(question,mode)
        log_question(question,config.index.query_log)#for testing dont forget to stop writing on final product
        print_hits(result,texts)

    if question:#one question and we stop
        answer(question)
        return
    print("ctrl+d to stop")
    ask_many(answer)

def print_hits(result:RetrievalResult,texts:dict[str,str])->None:
    if not result.final:
        print("No results")
    for place,hit in enumerate(result.final,start=1):
        notes=[]
        if result.mode=="hybrid":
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

def run_ask(args:argparse.Namespace)->None:
    from rag_fs.generate.answer import Assistant

    config=args.config
    question=read_question(args)
    docs=load_documents(config)
    retriever,mode,chunks=load_search(config,config.retrieval.top_k)
    assistant=Assistant(retriever,mode,chunks,docs,config)
    if not assistant.has_llm:
        print("there is no llm in the config, so only the sources are shown (see llm in configs/example.yaml)",file=sys.stderr)

    def answer(question:str)->None:
        print_answer(assistant.answer(question,show=lambda piece: print(piece,end="",flush=True)),question)#piece by piece

    def answer_or_clear(question:str)->None:
        if question=="/clear":
            assistant.memory.clear()
            print("the conversation was forgotten")
        else:
            answer(question)

    if question:#single question
        answer(question)
        return
    print("ctrl+d to stop, /clear to start a new conversation")
    ask_many(answer_or_clear)

def print_answer(answer:"Answer",question:str)->None:
    if not answer.sources:
        print("No results")
        return
    if answer.error:
        print(f"\nllm error: {answer.error}",file=sys.stderr)
    if answer.seconds is not None:
        print()
        print()
    print("Sources:")
    for source in answer.sources:
        line=f"[{source.number}] {source.file_path.as_posix()}"
        if answer.citations is not None and source.number not in answer.citations.cited:
            line+="  (not cited)"
        print(line)
    if answer.citations is not None and answer.citations.unknown:
        numbers=" ".join(f"[{number}]" for number in answer.citations.unknown)
        print(f"warning: the answer cites {numbers}, but there is no such source")
    times=f"search {answer.search_ms:.0f} ms"
    if answer.seconds is not None:
        times+=f", answer {answer.seconds:.1f} s"
    print(times)
    if answer.question!=question:
        print(f"greek: {answer.question}")
    print()

def run_label(args:argparse.Namespace)->None:
    from rag_fs.eval.label import check_queries,load_queries,split_topics
    from rag_fs.eval.label_cli import label_questions,print_queries

    path=Path(args.config.eval.queries)
    queries=load_queries(path)
    if args.list:
        print_queries(queries)
        return
    if args.split:
        if not queries:
            raise UserError(f"no questions in {path}")
        split_topics(queries,args.config.seed)
        save_jsonl(queries,path)
        for name in ("dev","test"):
            part=[query for query in queries if query.split==name]
            print(f"{name}: {len({query.topic_id for query in part})} topics, {len(part)} questions")
        return
    if args.delete is not None:
        gone=[query for query in queries if query.qid==args.delete]
        if not gone:
            raise UserError(f"no question {args.delete} in {path}")
        save_jsonl([query for query in queries if query.qid!=args.delete],path)
        for query in gone:
            print(f"deleted {query.qid}: {query.text}")
        return
    docs=load_documents(args.config)
    if args.check:
        problems=check_queries(queries,docs)
        for problem in problems:
            print(problem)
        print(f"{len(queries)} questions, {len(problems)} problems")
        if problems:
            sys.exit(1)
        return
    label_questions(docs,path,args.author)

def run_eval(args:argparse.Namespace)->None:
    from rag_fs.eval.report import print_summary
    from rag_fs.eval.run import all_ways,answer_files,evaluate,grep_rows,load_questions,right_chunks,run_files,save_run

    config=args.config
    strategy=config.chunking.strategy
    top_k=config.retrieval.top_k
    if top_k<K:
        raise UserError(f"retrieval.top_k in yaml should be at least {K}, because the metrics look at the first {K}")
    name=args.name
    if name is None:
        name=f"{args.split}-{strategy}-{datetime.now():%Y-%m-%d-%H%M%S}"
    if not name.strip() or name in (".","..") or Path(name).name!=name:
        raise UserError("--name should be a name and not a path")
    for path in run_files(config.eval.results,name):
        if path.exists():
            raise UserError(f"{path} exists, use another --name")
    queries,docs=load_questions(config,args.split)
    modes,reranks=asked_ways(args)
    retriever,_,chunks=load_search(config,top_k,modes[-1],reranks[-1])
    right=right_chunks(queries,list(chunks.values()),docs)
    searches=all_ways(modes,reranks,retriever.config,retriever.index,retriever.vectors,retriever.embedder,retriever.reranker,retriever.texts)
    length=sum(len(chunk.text) for chunk in chunks.values())/len(chunks)
    about=f"{len(queries)} question{'' if len(queries)==1 else 's'}, {len(chunks)} chunks ({strategy}, {length:.0f} characters on average)"
    print(f"{args.split}: {about}")
    model=retriever.embedder or retriever.reranker
    device=str(model.model.device) if model else "cpu"
    print(f"device {device}")
    if args.split=="test":
        print("the test questions are for the final numbers: run them once, after the settings are chosen")
    rows=evaluate(queries,right,searches,strategy,progress=progress("searched","questions"))
    end_progress()
    if args.mode is None:
        rows+=grep_rows(queries,docs)
    files=answer_files(queries,docs)
    rows=[{**row,**files[row["qid"]]} for row in rows]
    notes=[f"alfa eval, {datetime.now():%Y-%m-%d %H:%M}",f"split {args.split}, {about}",f"device {device}",
        f"sha256 of the questions {file_sha256(config.eval.queries)}",f"sha256 of the chunks {file_sha256(chunks_path(config))}"]
    path=save_run(rows,config,config.eval.results,name,notes)
    print_summary(rows,retriever.config.pool_size)
    print()
    print(f"saved in {path}")

def run_tune(args:argparse.Namespace)->None:
    from rag_fs.eval.report import print_tuning
    from rag_fs.eval.run import load_questions,save_run
    from rag_fs.eval.tune import SETTINGS,tune,variants
    from rag_fs.index.vector_cache import VectorCache

    config=args.config
    found=variants(config,{name:getattr(args,name) for name in SETTINGS})
    if len(found)==1:
        raise UserError("nothing to try, give values that are not in the yaml, for example --pool-size 20 50")
    queries,docs=load_questions(config,"dev")
    modes,reranks=asked_ways(args)
    embedder,reranker,cache=None,None,None
    if modes!=["bm25"]:
        from rag_fs.index.embedder import Embedder

        embedder=Embedder(config.models)
        cache=VectorCache(Path(config.index.vector_cache))
    if True in reranks:
        reranker=load_reranker(config)
    try:
        rows=tune(found,queries,docs,modes,reranks,embedder,reranker,cache,progress("tried","settings"),progress("embedded","chunks"))
    finally:
        if cache is not None:
            cache.close()
    end_progress()
    now=datetime.now()
    notes=[f"alfa tune, {now:%Y-%m-%d %H:%M}","tried "+", ".join(name for name,_ in found),f"sha256 of the questions {file_sha256(config.eval.queries)}"]
    path=save_run(rows,config,config.eval.results,f"tune-{now:%Y-%m-%d-%H%M%S}",notes)
    print_tuning(rows)
    print()
    print(f"saved in {path}")

def run_compare(args:argparse.Namespace)->None:
    from rag_fs.eval.compare import join_runs,load_results,pair_to_base,pairs
    from rag_fs.eval.report import print_comparison

    rows=load_results(args.results)
    choose=pairs
    if args.base is not None:
        rows=join_runs(rows,load_results(args.base))
        choose=pair_to_base
        print(f"{args.results.name} minus {args.base.name}")
    print_comparison(rows,args.metric,GROUPS[args.by],choose)

def run_sizes(args:argparse.Namespace)->None:
    total=0
    for name,size in sizes(args.config).items():
        print(f"{name:<16}{'-' if size is None else human_readable_bytes(size):>12}")
        total+=size or 0
    print(f"{'total':<16}{human_readable_bytes(total):>12}")

def run_failures(args:argparse.Namespace)->None:
    from rag_fs.eval.compare import load_results
    from rag_fs.eval.report import print_failures

    print_failures(load_results(args.results),GROUPS[args.by],args.list)

def run_times(args:argparse.Namespace)->None:
    from rag_fs.eval.compare import load_results
    from rag_fs.eval.report import print_times

    print_times(load_results(args.results))

def stats_line(name:str,stats:dict)->str:
    words=stats["words"]
    chars=stats["chars"]
    return (f"{name}: {stats['chunks']} chunks, {stats['empty']} empty, "
            f"words {words['mean']:.1f}/{words['median']:.1f}/{words['p90']}, chars {chars['mean']:.1f}/{chars['median']:.1f}/{chars['p90']}")

def print_sample(groups:dict[str,list[Chunk]],sample:int,seed:int)->None:
    for kind,chunks in groups.items():
        not_empty=[]
        for c in chunks:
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
