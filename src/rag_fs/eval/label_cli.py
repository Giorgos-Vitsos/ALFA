from collections import Counter
from datetime import date
from itertools import islice
import re
import readline#used for arrow keys
from rag_fs.eval.label import TYPES,Match,around,find_answer,EMPTY_FILE,find_text,fold,key_term_place,load_queries,make_span,missing_types,next_qid,save_queries,search_documents,search_files
from rag_fs.index.greeklish import GREEK
from rag_fs.models import Document,GoldSpan,Query

LANGUAGES=("en","el","greeklish")
PAGE=10#number of results

class Back(Exception):
    pass

def read(prompt:str)->str:
    typed=" ".join(input(prompt).split())
    if typed=="/back":#exit
        raise Back
    return typed

def label_questions(documents:list[Document],path,author:str|None)->None:
    folded=[fold(doc.raw_text) for doc in documents]
    queries=load_queries(path)
    print(f"{len(documents)} files, {len(queries)} questions in {path}")
    print("/back to leave a question, ctrl+d to stop")
    try:
        while not author:
            try:
                author=ask_author(queries)
            except Back:#nothing to go back
                pass
        while True:
            print()
            try:
                query=ask_query(documents,folded,queries,author)
            except Back:
                print("the question was not saved")
                continue
            queries.append(query)
            save_queries(queries,path)
            print(f"saved {query.qid}")
    except (EOFError,KeyboardInterrupt):
        print()

def ask_author(queries:list[Query])->str:
    if queries:
        last=queries[-1].author
        return read(f"author (enter: {last}): ") or last
    return read("author: ")

def ask_query(documents:list[Document],folded:list[str],queries:list[Query],author:str)->Query:
    text=""
    while not text:
        text=read("question: ")
    topic=ask_topic(queries)
    kind=ask_type()
    language=ask_language(text)
    key_term=None
    if kind=="lexical":
        key_term=ask_key_term(text)
    gold=ask_gold(documents,folded)
    place=None
    if key_term is not None:
        place=key_term_place(key_term,gold)
        while place is None:#the word must be in the answer or in the name of its file
            print(f"{key_term} is not in the answer or in the path of its file, choose again (enter takes the whole sentence)")
            gold=ask_gold(documents,folded)
            place=key_term_place(key_term,gold)
    return Query(qid=next_qid(queries),topic_id=topic,evidence_type=kind,split="",text=text,gold=gold,author=author,language=language,created=date.today().isoformat(),key_term=key_term,key_term_loc=place)

def ask_topic(queries:list[Query])->str:
    last="t01"
    biggest=0
    for query in queries:
        last=query.topic_id
        biggest=max(biggest,int(query.topic_id[1:]))
    while True:
        typed=read(f"topic (enter: {last}, or new, or a number): ").lower()
        if not typed:
            return last
        if typed=="new":
            return f"t{biggest+1:02d}"
        number=re.fullmatch(r"t?([0-9]+)",typed)#a single num counts as the correct topic
        if number and int(number[1])>0:
            return f"t{int(number[1]):02d}"

def ask_type()->str:
    while True:
        typed=read(f"type ({', '.join(TYPES)}): ").lower()
        fits=[kind for kind in TYPES if kind.startswith(typed)]
        if len(fits)==1:#only one match
            return fits[0]

def ask_language(text:str)->str:
    guess="en"
    if GREEK.search(fold(text)):
        guess="el"
    while True:
        typed=read(f"language ({', '.join(LANGUAGES)}, enter: {guess}): ").lower()
        if not typed:
            return guess
        if typed in LANGUAGES:
            return typed

def ask_key_term(text:str)->str:
    while True:
        typed=read("the exact word or name of the question: ")
        if find_text(fold(text),typed):
            return typed
        print("the question does not have it")

def ask_gold(documents:list[Document],folded:list[str])->list[GoldSpan]:
    gold=[]
    while True:
        if gold:
            words=read("search for one more answer (enter: save): ")
            if not words:
                return gold
        else:
            words=read("search words in the files (or file: NAME for a file without text): ")
            if not words:
                continue
        if words.lower().startswith("file:"):#the whole file is the anwser
            match=choose_match(search_files(documents,words[5:]))
            if match is None:
                continue
            if match.document.sha256==EMPTY_FILE:
                print("this file is empty, it cannot be an answer")
                continue
            if match.document.raw_text.strip():
                print("this file has text, search for the answer inside it")
                continue
            span=make_span(match)
        else:
            match=choose_match(search_documents(documents,folded,words))
            if match is None:
                continue
            span=ask_answer(match)
        if span in gold:
            print("this one is already in")
        else:
            gold.append(span)

def choose_match(found)->Match|None:
    shown=[]
    show_more(found,shown)
    if not shown:
        print("nothing found")
        return None
    while True:
        typed=read("which one (m: more, enter: search again): ").lower()
        if not typed:
            return None
        if typed=="m":
            if not show_more(found,shown):
                print("no more")
        elif re.fullmatch("[0-9]+",typed) and 1<=int(typed)<=len(shown):#must choose something valid
            return shown[int(typed)-1]
        else:
            print(f"give a number from 1 to {len(shown)}")

def show_more(found,shown:list[Match])->list[Match]:
    page=list(islice(found,PAGE))
    for match in page:
        shown.append(match)
        print(f"{len(shown):3}. {match.document.file_path}")
        if match.start<match.end:
            print(f"     {around(match.document.raw_text,match.start,match.end)}")#the text around the result
        elif match.document.raw_text.strip():
            print(f"     ({len(match.document.raw_text)} characters)")
        else:
            print("     (no text)")
    return page

def ask_answer(match:Match)->GoldSpan:
    text=match.document.raw_text
    start,end=match.start,match.end
    whole=find_answer(text,start,end,"")
    assert whole is not None
    print(f"sentence: {text[whole[0]:whole[1]]}")
    while True:
        place=find_answer(text,start,end,read("answer (enter: the whole sentence, or type the part): "))
        if place is not None:
            span=make_span(Match(match.document,place[0],place[1]))
            print(f"answer: {span.text}")
            return span
        print("this is not near the result")

def print_queries(queries:list[Query])->None:
    for query in queries:
        print(f"{query.qid}  {query.topic_id}  {query.evidence_type:10}  {query.language:9}  {query.text}")
    print(f"{len(queries)} questions, {len({query.topic_id for query in queries})} topics")
    if not queries:
        return
    print("types: "+counts(query.evidence_type for query in queries))
    print("languages: "+counts(query.language for query in queries))
    for topic,types in missing_types(queries).items():
        print(f"missing in {topic}: {', '.join(types)}")

def counts(names)->str:
    return ", ".join(f"{name} {count}" for name,count in Counter(names).most_common())
