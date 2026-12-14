import logging
import os
import sys

LINE_START="\r\033[K"#clears line for warnings

def show_warnings()->None:
    logging.basicConfig(format=LINE_START+"%(message)s",level=logging.WARNING,stream=sys.stderr)
    hide_library_messages()

def hide_library_messages()->None:
    os.environ.setdefault("TRANSFORMERS_VERBOSITY","error")
    os.environ.setdefault("TQDM_DISABLE","1")
    logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
