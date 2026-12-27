import re
from functools import cache
from pathlib import Path
from rag_fs.index.tokenizer import STOP_WORDS,normalize
from rag_fs.index.typos import TypoIndex

GREEK_PAIRS = {"ου": "u", "αι": "e", "ει": "i", "οι": "i", "υι": "i", "αυ": "av", "ευ": "ev",
               "μπ": "b", "ντ": "d", "γκ": "g", "γγ": "g"}
GREEK_ONE = {
    "α": "a","β": "v","γ": "g","δ": "d","ε": "e","ζ": "z","η": "i","θ": "th","ι": "i","κ": "k","λ": "l",
    "μ": "m","ν": "n","ξ": "x","ο": "o","π": "p","ρ": "r","σ": "s","τ": "t","υ": "i","φ": "f","χ": "x",
    "ψ": "ps","ω": "o"
}
LATIN_PAIRS = {"th": ["th", "ti"], "ch": ["x"], "ks": ["x"], "ph": ["f", "pi"], "ou": ["u"], "ai": ["e","ai"],
               "ei": ["i","ei"], "oi": ["i","oi"], "ui": ["i"], "au": ["av"], "af": ["av", "af"], "eu": ["ev"],
               "ef": ["ev", "ef"], "ey": ["ev"], "ay": ["av"], "oo": ["u"], "mp": ["b"], "nt": ["d"], "gk": ["g"], "gg": ["g"]}
LATIN_ONE = {"b": ["b", "v"], "c": ["k"], "h": ["i", "x"], "u": ["u", "i"], "w": ["o"], "y": ["i","g"], "8": ["th"],"0":["th"],"3":["x"]}
MAX_KEYS=64#the number of different char tries
NEAR_KEY_LENGTH = 6#the number of chars we need to search
KEEP = frozenset({"os", "meta", "pos", "ton", "tin","pros","ego","su","sas"})#english that shouldnt get mixed with greek
SHORT_FORMS={"gt":"γιατι","dld":"δηλαδη","nmz":"νομιζω","nmzw":"νομιζω","tpt":"τιποτα","tpta":"τιποτα","kt":"κατι","ksr":"ξερω","tn":"την","mn":"μην","sn":"σαν"}
GREEK = re.compile(r"[α-ω]")
LATIN_WORD = re.compile(r"[a-z038]*[a-z][a-z038]*")
EDGES = re.compile(r"^\W+|\W+$")
PARTS = re.compile(r"^(\W*)(.*?)(\W*)$",re.DOTALL)
COMMON_ENGLISH=3000#threshold in the list
QUESTION_WORDS={"ποτε":"πότε","που":"πού","πωσ":"πώς"}
WORDLISTS=Path(__file__).parent/"wordlists"

class GreeklishLookup:
    vocabulary:dict[str,int]
    near_keys: TypoIndex | None

    def __init__(self,vocabulary:dict[str,int],near:bool=True):
        self.vocabulary=vocabulary
        self.by_key={}
        key_df={}
        for word in vocabulary:
            if is_greek(word):
                key=greek_key(word)
                self.by_key.setdefault(key, []).append(word)
                key_df[key]=max(key_df.get(key,0),vocabulary[word])
        self.stop_keys=set()
        if near:
            self.near_keys=TypoIndex(key_df,distance=near_key_distance)
        else:
            self.near_keys=None
        for word in STOP_WORDS:
            if is_greek(word):
                self.stop_keys.add(greek_key(word))

    def is_small(self,word)->bool:
        if word in SHORT_FORMS :
            return SHORT_FORMS[word] in STOP_WORDS
        if not is_latin(word) or word in KEEP:
            return False
        return bool(latin_keys(word) & self.stop_keys)

    def to_greek(self,word,limit=3,near=True)->list[str]:
        if word in SHORT_FORMS:
            return [SHORT_FORMS[word]]
        if not is_latin(word):
            return []
        found=set()
        for key in latin_keys(word):
            found.update(self.by_key.get(key,[]))
        if not found and near and self.near_keys is not None:
            for key in latin_keys(word):
                for near_key in self.near_keys.near(key,limit=None):
                    found.update(self.by_key[near_key])
        ranked=sorted(found,key=lambda greek:(-self.vocabulary[greek],greek))#sort by freq and the alphabeticaly
        return ranked[:limit]
        
def is_greek(word:str)->bool:
    greek=re.search(GREEK,word)
    if greek is not None:
        return True
    return False

def is_latin(word:str)->bool:
    latin=re.fullmatch(LATIN_WORD,word)
    if latin is not None:
        return True
    return False

def single(key: str) -> str:
    return re.sub(r"(.)\1+", r"\1", key)

def greek_key(word: str) -> str:
    out, i = [], 0
    while i < len(word):
        if word[i:i + 2] in GREEK_PAIRS:
            out.append(GREEK_PAIRS[word[i:i + 2]])
            i += 2
        else:
            out.append(GREEK_ONE.get(word[i], word[i]))
            i += 1
    return single("".join(out))

def latin_keys(word: str) -> set[str]:
    keys, i = [""], 0
    while i < len(word):
        if word[i:i + 2] in LATIN_PAIRS:
            options, i = LATIN_PAIRS[word[i:i + 2]], i + 2
        else:
            options, i = LATIN_ONE.get(word[i], [word[i]]), i + 1
        keys = [k + o for k in keys for o in options][:MAX_KEYS]
    return {single(k) for k in keys}

def expand_query(tokens:list[str],lookup:GreeklishLookup,typos:TypoIndex|None=None,general:"GeneralWords|None"=None)-> list[list[str]]:
    out=[]
    for token in tokens:
        if not is_latin(token):#already greek or num
            group=[token]
            if typos is not None:
                group.extend(typos.near(token))
            out.append(group)                    
            continue
        if drops(token,lookup,general):#too small to care
            continue
        group=[]
        if token not in SHORT_FORMS:
            group.append(token)
        greek=[]                   
        for g in lookup.to_greek(token):
            if g not in STOP_WORDS:
                greek.append(g)
        group.extend(greek)
        if not greek and typos is not None:
            group.extend(typos.near(token))
        out.append(group)
    return out

def near_key_distance(key)->int:
    if len(key)>=NEAR_KEY_LENGTH:
        return 1
    else:
        return 0

def final_sigma(word:str)->str:
    if word.endswith("σ"):
        word=word[:-1]+"ς"
    return word

def fits(latin:str,greek:str)->bool:
    return len(latin)<=2*len(greek) and len(greek)<=2*len(latin)#a greek letter can be represented max by 2 char

def load_wordlist(path:Path)->dict[str,int]:
    counts={}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts=line.split()
        if len(parts)==2 and parts[1].isdigit():
            counts[parts[0]]=counts.get(parts[0],0)+int(parts[1])
    return counts

class GeneralWords:
    def __init__(self,greek:dict[str,int],english:dict[str,int]):
        self.count={}
        self.display={}#how its normally written
        best:dict[str,int]={}
        for word,times in greek.items():
            norm=normalize(word)
            if not is_greek(norm):
                continue
            self.count[norm]=self.count.get(norm,0)+times#all displays up the same weight
            if times>best.get(norm,0):#if that display is more popular then that becomes the main display
                best[norm]=times
                self.display[norm]=word.lower()
        self.by_key={}
        for norm in self.count:
            self.by_key.setdefault(greek_key(norm),[]).append(norm)
        ranked=sorted(english,key=lambda word:-english[word])#the most common first
        self.english_rank={}
        for place,word in enumerate(ranked,start=1):
            self.english_rank.setdefault(word.lower(),place)

    def to_greek(self,word:str)->str|None:
        if not is_latin(word):
            return None
        found=[]
        for key in latin_keys(word):
            for greek in self.by_key.get(key,[]):
                if fits(word,greek):
                    found.append(greek)
        if not found:
            return None
        return max(found,key=lambda greek:(self.count[greek],greek))

    def is_english(self,word:str)->bool:
        return word in self.english_rank

    def common_english(self,word:str)->bool:
        return self.english_rank.get(word,COMMON_ENGLISH+1)<=COMMON_ENGLISH

def drops(word:str,lookup:GreeklishLookup,general:GeneralWords|None=None)->bool:
    if general is not None and len(word)>1 and general.common_english(word):
        return False
    return lookup.is_small(word)

@cache
def general_words()->GeneralWords:
    return GeneralWords(load_wordlist(WORDLISTS/"el_50k.txt"),load_wordlist(WORDLISTS/"en_50k.txt"))

def question_language(question:str,lookup:GreeklishLookup,general:GeneralWords)->str:
    greek=0
    english=0
    for part in question.split():
        word=EDGES.sub("",normalize(part))
        if not is_latin(word):
            continue
        small=lookup.is_small(word)#a small greek word written in latin
        english_small=word in STOP_WORDS
        if small and not english_small:
            if drops(word,lookup,general):
                greek+=1
        elif english_small and not small:
            english+=1
        elif not small:#a normal word
            sounds_greek=pick_greek(word,lookup,general,near=False) is not None
            if sounds_greek and not general.is_english(word):
                greek+=1
            elif not sounds_greek and general.common_english(word):
                english+=1
    if greek>english:
        return "greeklish"
    if english>greek:
        return "english"
    return "unknown"

def pick_greek(word:str,lookup:GreeklishLookup,general:GeneralWords,near:bool=True)->str|None:
    for greek in lookup.to_greek(word,near=False):#how the user writes it
        if fits(word,greek):
            return greek
    in_list=general.to_greek(word)
    if in_list is not None:#how its written in the dir
        return in_list
    if near:#close match in our text
        for greek in lookup.to_greek(word):
            if fits(word,greek):
                return greek
    return None

def show(norm:str,general:GeneralWords,starts:bool)->str:
    if starts and norm in QUESTION_WORDS:
        return QUESTION_WORDS[norm]
    if norm in general.display:
        return general.display[norm]
    return final_sigma(norm)

def greek_question(question:str,lookup: GreeklishLookup,general:GeneralWords|None=None)->str:
    if general is None:
        return files_question(question,lookup)
    language=question_language(question,lookup,general)
    if language=="english":
        return question
    if language=="unknown":
        return files_question(question,lookup,general)
    out=[]
    starts=True
    for part in question.split():
        word=EDGES.sub("",normalize(part))
        if not is_latin(word):
            out.append(part)
        elif word in SHORT_FORMS:
            if SHORT_FORMS[word] not in STOP_WORDS:
                out.append(show(SHORT_FORMS[word],general,starts))
        elif lookup.is_small(word):
            pass#we dont need them in search
        elif general.common_english(word):
            out.append(part)
        else:
            greek=pick_greek(word,lookup,general)
            if greek is not None and greek not in STOP_WORDS:
                out.append(show(greek,general,starts))
            else:
                out.append(part)
        starts=bool(re.search(r"[,.;?!:]$",part))
    return " ".join(out)

def greek_sentence(question:str,lookup:GreeklishLookup,general:GeneralWords)->str:
    if question_language(question,lookup,general)!="greeklish":
        return question
    out=[]
    starts=True
    for part in question.split():
        match=PARTS.match(part)
        assert match is not None
        before,core,after=match.groups()
        word=normalize(core)
        greek=None
        if is_latin(word):
            if word in SHORT_FORMS:
                greek=SHORT_FORMS[word]
            elif lookup.is_small(word) or not general.common_english(word):
                greek=pick_greek(word,lookup,general)
        if greek is None:
            out.append(part)
        else:
            out.append(before+show(greek,general,starts)+after)
        starts=bool(re.search(r"[,.;?!:]$",part))
    return " ".join(out)

def files_question(question:str,lookup: GreeklishLookup,general:GeneralWords|None=None)->str:#only with the words of the files
    out=[]
    changed_flag=False
    for part in question.split():
        word=EDGES.sub("",normalize(part))
        if not is_latin(word):#greek
            out.append(part)#we keep the original to not lose data
        elif word in SHORT_FORMS and SHORT_FORMS[word] not in STOP_WORDS:#abreviation
            out.append(SHORT_FORMS[word])
            changed_flag=True
        elif drops(word,lookup,general):
            out.append(None)
        else:
            similars=lookup.to_greek(word)
            keep=[]
            for similar in similars:
                if similar not in STOP_WORDS:
                    keep.append(similar)
            if keep and lookup.vocabulary.get(keep[0],0)>lookup.vocabulary.get(word,0):#the greek is most known that the english 
                out.append(final_sigma(keep[0]))
                changed_flag=True
            else:
                out.append(part)
    if not changed_flag:
        return question
    final_out=[]
    for i in out:
        if i is not None:
            final_out.append(i)
    return " ".join(final_out)
