import re
from dataclasses import dataclass

CODE=re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`",re.DOTALL)
CITATION=re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")

@dataclass(frozen=True)
class Citations:
    cited:list[int]
    unknown:list[int]

def check_citations(answer:str,known:list[int])->Citations:
    cited=[]
    unknown=[]
    text=CODE.sub(" ",answer)
    for match in CITATION.finditer(text):
        for part in match.group(1).split(","):
            number=int(part)
            found=cited if number in known else unknown
            if number not in found:
                found.append(number)
    return Citations(cited=cited,unknown=unknown)
