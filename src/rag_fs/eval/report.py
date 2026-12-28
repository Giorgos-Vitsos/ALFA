import io
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean
from rag_fs.eval.compare import MIN_TOPICS,between,change,compare,failures,join_runs,load_results,means,pair_to_base,pairs,split_by,times
from rag_fs.eval.rows import GROUPS,HIT_K,K,LOST,METRICS,pair_name,way_name,way_of
from rag_fs.eval.run import run_files,summary
from rag_fs.models import TYPES,UserError,safe_path

COMPARISONS=(("mrr","type"),("mrr","language"),("recall","type"),(f"hit@{K}","quality"),("file-mrr","type"))

def load_runs(results:Path,base:Path|None=None)->tuple:
    rows=load_results(results)
    if base is None:
        return rows,pairs
    return join_runs(rows,load_results(base)),pair_to_base

def run_name(results:Path,base:Path|None=None)->str:
    return results.name if base is None else f"{results.name} minus {base.name}"

def run_notes(results:Path)->list[str]:
    path=results.with_suffix(".yaml")
    if not path.is_file():
        return []
    lines=path.read_text(encoding="utf-8",errors="replace").splitlines()
    return [line[2:] for line in lines if line.startswith("# ")]

def save_report(results:Path,base:Path|None=None)->Path:
    rows,choose=load_runs(results,base)
    name=results.stem if base is None else f"{results.stem}-minus-{base.stem}"
    path=run_files(results.parent,name)[-1]
    if path==results:
        raise UserError(f"{path} would be replaced by the report, rename it to .csv")
    text=io.StringIO()
    with redirect_stdout(text):
        print(run_name(results,base))
        for run in (results,base):
            if run is not None:
                print_notes(run)
        print_report(rows,choose)
    with safe_path(path) as temp:
        temp.write_text(text.getvalue(),encoding="utf-8")
    return path

def print_notes(results:Path)->None:
    notes=run_notes(results)
    if notes:
        print()
        print(f"{results.name}:")
        for note in notes:
            print(f"    {note}")

def print_title(text:str)->None:
    print()
    print()
    print(f"===== {text} =====")

def print_report(rows:list[dict],choose=pairs)->None:
    print_title("averages")
    print_summary(rows)
    for metric,by in COMPARISONS:
        print_title(f"{metric} by {by}")
        print_comparison(rows,metric,GROUPS[by],choose)
    print_title("failures by type")
    print_failures(rows,GROUPS["type"],True)
    print_title("failures by quality")
    print_failures(rows,GROUPS["quality"])
    print_title("times")
    print_times(rows)

def print_summary(rows:list[dict],pool_size:int|None=None)->None:
    print_table("all",rows,pool_size)
    for kind in TYPES:
        part=[row for row in rows if row["evidence_type"]==kind]
        if part:
            print_table(kind,part,pool_size)

def print_table(title:str,rows:list[dict],pool_size:int|None)->None:
    count=len({row["qid"] for row in rows})
    print()
    print(f"{title}, {count} question{'' if count==1 else 's'}")
    names=["recall" if pool_size is None else f"recall@{pool_size}","hit@1",f"hit@{K}",f"mrr@{K}","mrr if found",f"ndcg@{K}","file hit@1",f"file hit@{K}",f"file mrr@{K}","ms"]
    widths=[max(len(name),6)+3 for name in names]
    print(f"{'':<22}"+"".join(f"{name:>{width}}" for name,width in zip(names,widths)))
    for line in summary(rows):
        way=way_name(way_of(line)," + ")
        numbers=[]
        for key in ("recall","hit_1",HIT_K,"mrr","mrr_found","ndcg","file_hit_1",f"file_{HIT_K}","file_mrr"):
            numbers.append("-" if line[key] is None else f"{line[key]:.3f}")
        numbers.append("-" if line["ms"] is None else f"{line['ms']:.1f}")
        print(f"{way:<22}"+"".join(f"{number:>{width}}" for number,width in zip(numbers,widths)))

def show_number(number:float,metric:str,sign:bool=False)->str:
    digits=1 if metric=="ms" else 3
    number=round(number,digits)+0.0#+0 makes -0 go back to 0
    return f"{number:+.{digits}f}" if sign else f"{number:.{digits}f}"

def show_range(line:dict,metric:str,sign:bool=False)->str:
    return f"({show_number(line['low'],metric,sign)} to {show_number(line['high'],metric,sign)})"

def show_p(p:float)->str:
    return "<0.001" if p<0.001 else f"{p:.3f}"

def count(rows:list[dict],column:str)->int:
    return len({row[column] for row in rows})

def print_comparison(rows:list[dict],metric:str,column:str,choose=pairs)->None:
    whole={"all":rows}
    parts=split_by(rows,column)
    print(f"{metric}, {count(rows,'qid')} questions, {count(rows,'topic_id')} topics")
    print("in brackets: the range where the number falls in 95% of the draws of other topics")
    print_means(means(whole|parts,metric),metric)
    small=[name for name,part in parts.items() if count(part,"topic_id")<MIN_TOPICS]
    if small:
        print(f"without {', '.join(small)}: fewer than {MIN_TOPICS} topics")
    if not choose(rows,metric):
        print()
        print("nothing to compare: the file needs two ways that differ only in the mode or only in the reranker")
    else:
        print_pairs("all the questions",compare(whole,metric,choose),metric)
        print_pairs("in each group",compare(parts,metric,choose),metric)
    print_between(between(parts,metric,choose),metric)

def print_means(lines:list[dict],metric:str)->None:
    print()
    if not lines:
        print(f"no averages: fewer than {MIN_TOPICS} topics")
        return
    groups=list(dict.fromkeys(line["group"] for line in lines))
    cells={(line["way"],line["group"]):line for line in lines}
    print(f"{'average':<20}"+"".join(f"{group:>24}" for group in groups))
    for way in dict.fromkeys(line["way"] for line in lines):
        texts=[]
        for group in groups:
            line=cells.get((way,group))
            texts.append("-" if line is None else f"{show_number(line['mean'],metric)} {show_range(line,metric)}")
        print(f"{way_name(way):<20}"+"".join(f"{text:>24}" for text in texts))

def print_pairs(title:str,lines:list[dict],metric:str)->None:
    if not lines:
        return
    tested=METRICS[metric][1] is not None
    print()
    print(f"{'first minus second, '+title:<50}{'difference':>30}{'higher':>9}{'lower':>7}{'same':>6}"+(f"{'p':>9}{'p holm':>9}" if tested else ""))
    for line in lines:
        name=pair_name(line["a"],line["b"])
        if line["group"]!="all":
            name=f"{line['group']}: {name}"
        same=line["questions"]-line["higher"]-line["lower"]
        numbers=f"{show_number(line['mean'],metric,True)} {show_range(line,metric,True)}"
        ps=f"{show_p(line['p']):>9}{show_p(line['p_holm']):>9}" if tested else ""
        print(f"{name:<50}{numbers:>30}{line['higher']:>9}{line['lower']:>7}{same:>6}{ps}")

def print_between(lines:list[dict],metric:str)->None:
    if not lines:
        return
    print()
    print(f"{'one group minus the other':<54}{'difference':>30}")
    for line in lines:
        name=f"{line['first']} - {line['second']}: {line['what']}"
        print(f"{name:<54}{show_number(line['mean'],metric,True)+' '+show_range(line,metric,True):>30}")

def print_failures(rows:list[dict],column:str,names:bool=False)->None:
    print(f"failed: the right text is not in the first {K}")
    group=None
    for line in failures({"all":rows}|split_by(rows,column)):
        if line["group"]!=group:
            group=line["group"]
            print()
            title=f"{group}, {line['questions']} question{'' if line['questions']==1 else 's'}"
            print(f"{title:<30}{'failed':>14}"+"".join(f"{place:>16}" for place in LOST))
        failed=sum(len(qids) for qids in line["lost"].values())
        share=f"{failed} ({failed/line['questions']:.0%})"
        print(f"{way_name(line['way']):<30}{share:>14}"+"".join(f"{len(qids):>16}" for qids in line["lost"].values()))
        if names:
            for place,qids in line["lost"].items():
                if qids:
                    print(f"    {way_name(line['way'])}, {place}: {', '.join(qids)}")

def print_times(rows:list[dict])->None:
    questions=count(rows,"qid")
    print(f"{questions} question{'' if questions==1 else 's'}, times in ms")
    print()
    print(f"{'way':<20}{'stage':<14}{'median':>10}{'p95':>10}")
    for line in times(rows):
        print(f"{way_name(line['way']):<20}{line['stage']:<14}{show_number(line['median'],'ms'):>10}{show_number(line['p95'],'ms'):>10}")
    print()
    print("p95: 95% of the searches were at least this fast")

def by_setting(rows:list[dict])->dict[str,list[dict]]:
    parts={}
    for row in rows:
        parts.setdefault(row["setting"],[]).append(row)
    return parts

def print_tuning(rows:list[dict])->None:
    parts=by_setting(rows)
    base=parts["yaml"]
    ways=list(dict.fromkeys(way_of(row) for row in rows))
    print(f"mrr@{K} on dev, {len({row['qid'] for row in rows})} questions")
    print(f"{'setting':<22}{'chars':>7}"+"".join(f"{way_name(way):>15}" for way in ways)+f"{'average':>10}{'minus the yaml':>28}")
    for name,part in parts.items():
        line=f"{name:<22}{part[0]['chunk_chars']:>7}"
        for way in ways:
            line+=f"{mean(row['rr'] for row in part if (row['mode'],row['rerank'])==way):>15.3f}"
        line+=f"{mean(row['rr'] for row in part):>10.3f}"
        diff=change(part,base) if name!="yaml" else None
        line+=f"{'-' if diff is None else show_number(diff['mean'],'mrr',True)+' '+show_range(diff,'mrr',True):>28}"
        print(line)
    print("chars: the average length of a chunk. Longer chunks hold an answer more easily, so they gain a little without a better search")
    print("in brackets: the range where the difference falls in 95% of the draws of other topics. If it has 0 inside, keep the yaml")
