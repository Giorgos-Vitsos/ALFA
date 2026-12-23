from rag_fs.models import Chunk,GoldSpan

def is_relevant(chunk:Chunk,golds:list[GoldSpan])->bool:
    for gold in golds:
        if chunk.file_path!=gold.file_path:
            continue
        if chunk.char_start==gold.char_start and chunk.char_end==gold.char_end:#whole chunk in the answer sheet
            return True
        max_start=max(chunk.char_start,gold.char_start)
        min_end=min(chunk.char_end,gold.char_end)
        overlap=min_end-max_start
        min_len=min(len(gold.text),len(chunk.text))#min so we never ask something impossible
        if overlap>=min_len*0.5:
            return True
    return False

def relevant_chunks(chunks:list[Chunk],golds)->set[str]:
    relevant=set()
    for chunk in chunks:
        if is_relevant(chunk,golds):
            relevant.add(chunk.chunk_id)
    return relevant