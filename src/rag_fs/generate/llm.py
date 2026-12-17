import json
from collections.abc import Iterable,Iterator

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
