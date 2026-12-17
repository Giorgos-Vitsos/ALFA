import json
import os
from collections.abc import Iterable,Iterator
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request,urlopen
from rag_fs.config import LLMConfig

class LLMError(Exception):
    pass

def read_event(data:str)->dict:
    try:
        event=json.loads(data)
    except json.JSONDecodeError as e:
        raise LLMError(f"cant read what the llm sent: {data[:100]}") from e
    if not isinstance(event,dict):
        raise LLMError(f"cant read what the llm sent: {data[:100]}")
    error=event.get("error")
    if error:
        if isinstance(error,dict):
            error=error.get("message",error)
        raise LLMError(f"the llm stopped with an error: {error}")
    return event

def read_pieces(lines:Iterable[bytes])->Iterator[str]:
    finish=None
    empty=True
    for line in lines:
        text=line.decode("utf-8").strip()
        if not text.startswith("data:"):#we dont need it for the anwser
            continue
        data=text.removeprefix("data:").strip()
        if data=="[DONE]":
            finish=finish or "stop"
            break
        event=read_event(data)
        if not event.get("choices"):
            continue
        choice=event["choices"][0]
        piece=choice.get("delta",{}).get("content")
        if piece:#the word
            empty=False
            yield piece
        finish=choice.get("finish_reason") or finish
    if finish is None:
        raise LLMError("the llm stopped before the end of the answer")
    if finish=="length":
        raise LLMError("the answer was cut, it reached max_tokens")
    if empty:
        raise LLMError("the llm gave an empty answer")

def ask(messages:list[dict[str,str]],config:LLMConfig)->Iterator[str]:
    if config.provider=="none":
        raise LLMError("there is no llm in the config")
    headers={"Content-Type":"application/json"}
    if config.api_key_env:
        key=os.environ.get(config.api_key_env,"").strip()
        if not key:
            raise LLMError(f"the api key is missing, put it in the environment variable {config.api_key_env}")
        headers["Authorization"]=f"Bearer {key}"
    body={"model":config.model,"messages":messages,"stream":True,"max_tokens":config.max_tokens,"temperature":config.temperature}
    request=Request(config.base_url.rstrip("/")+"/chat/completions",data=json.dumps(body).encode("utf-8"),headers=headers)
    try:
        with urlopen(request,timeout=config.timeout) as response:
            yield from read_pieces(response)
    except HTTPError as e:
        raise LLMError(f"the llm refused, error {e.code}: {e.read(300).decode('utf-8','replace')}") from e
    except (OSError,HTTPException) as e:
        raise LLMError(f"cant talk to the llm at {config.base_url}, is it open? ({e})") from e
