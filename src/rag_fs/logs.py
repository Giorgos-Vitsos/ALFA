import logging
import os
import sys
from collections.abc import Callable

LINE_START="\r\033[K"#clears line for warnings

def show_warnings()->None:
    logging.basicConfig(format=LINE_START+"%(message)s",level=logging.WARNING,stream=sys.stderr)
    hide_library_messages()

def hide_library_messages()->None:
    os.environ.setdefault("TRANSFORMERS_VERBOSITY","error")
    os.environ.setdefault("TQDM_DISABLE","1")
    logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

def progress(verb:str,things:str)->Callable[...,None]:
    def show(done:int,total:int,where:str="")->None:
        inside=f" in {where}" if where else ""
        print(f"{LINE_START}{verb} {done}/{total} {things}{inside}",end="",file=sys.stderr,flush=True)
    return show

def end_progress()->None:
    print(file=sys.stderr)#ends the progress line
