from pathlib import Path
import pymupdf
from .tables import format_rows
from .pages import block_texts,drop_repeated,drop_repeated_edges,edge_key,fix_text_block,get_words,join_broken_pages
from .ocr import fix_lookalikes,read_sampled,run_ocr,word_counts
from .text import WORD,count_chars,fix_suspicious_text,heading,slide_heading,word_share
from PIL import Image
from rag_fs.config import OCRConfig

pymupdf.no_recommend_layout()#both hide useless notifications
pymupdf.TOOLS.mupdf_display_errors(False)

EDGE=0.12#the top and bottom part of a page
TABLE_START=0.15#if a table starts here it might be cut
TABLE_END=0.85#if a table ends here it might be cut
CHAR_COUNT_OCR_FLAG=50
OCR_MORE=2#ocr replaces if text is this time more than normal parser
SUSPICIOUS_WORD_RATIO=0.2
CONTROL_CHAR_RATIO_FILTER=0.2#if we have more than that then the text is probably broken
JUNK_WORDS=0.3#a page with a picture and fewer words than this share may hide a scan behind a broken text layer (L55)
JUNK_MIN_TOKENS=20#fewer tokens than this are too few to judge

def read_pdf(path:Path,ocr: OCRConfig=OCRConfig())->tuple[str,bool]:
    with pymupdf.open(path) as file:
        if file.needs_pass:#if its password protected
            raise ValueError(f"The pdf {path} is password protected and cant be parsed")
        pages,titles=drop_headers(page_blocks(file))#we remove the noise data
        scanned=ocr_pages(file,pages,ocr)
        slides=is_slides(file)
        bookmarks=file.get_toc()
    titles.extend(drop_ocr_headers(pages,scanned))
    restore_titles(pages,titles)
    slide_titles=add_headings(pages,bookmarks,slides)
    return pages_text(pages,slides,slide_titles,set(scanned)),len(scanned)>0#len is ocr flag if >0 then ocr was used

def page_blocks(file)->list[tuple[float,list[tuple[float,float,str,list[list[str]]|None]]]]:#the text blocks and tables of every page with their place
    pages=[]
    last=None
    for page in file:
        tables,last=page_tables(page,last)
        blocks=[]
        placed=set()
        for block in page.get_text("blocks"):
            if block[6]!=0:#block[6] is the type and 0 is text
                continue
            index=table_at(block,tables)
            if index is None:#not a table
                blocks.append((block[1],block[3],block[4],None))
            elif index not in placed:
                placed.add(index)
                blocks.append((block[1],block[3],"",tables[index][1]))
        for index,(box,rows) in enumerate(tables):
            if index not in placed:
                blocks.append((box[1],box[3],"",rows))
        if is_suspicious(blocks):
            fix_suspicious_blocks(blocks)
        pages.append((page.rect.height, blocks))
    return pages

def ocr_pages(file,pages:list[list[tuple[str,list[list[str]]|None]]],ocr:OCRConfig)->list[int]:#swaps the blocks of scanned pages with the ocr text
    if ocr.engine=="none":
        return []
    candidates=[]#candidates for ocr
    for index,page in enumerate(file.pages()):#we check for ocr inside the pdf page
        if needs_ocr(page,pages[index]):
            candidates.append(index)
    found=read_sampled(candidates,lambda index: ocr_page(file.load_page(index),pages[index],ocr))
    for index,text in found.items():
        pages[index]=[(block,None) for block in text.split("\n\n")]#we swap the block for the ocr one
    return sorted(found)#OCR parsed page indexes

def ocr_page(page,blocks:list[tuple[str,list[list[str]]|None]],ocr:OCRConfig)->str|None:
    pix=page.get_pixmap(dpi=ocr.dpi)
    text=run_ocr(Image.frombytes("RGB",(pix.width,pix.height),pix.samples),ocr)
    if text is None:
        return None
    page_chars=useful_chars(blocks)
    if 0<page_chars<CHAR_COUNT_OCR_FLAG and useful_chars([(text,None)])<=OCR_MORE*page_chars:#a short page keeps its own text
        return None
    if is_junk(blocks) and word_share(text)[1]<=page_words(blocks)[1]:#the OCR must read more words
        return None
    return text

def page_words(blocks:list[tuple[str,list[list[str]]|None]])->tuple[int,float]:
    parts=[]
    for text,rows in blocks:
        parts.extend(block_texts(text,rows))
    return word_share(" ".join(parts))

def is_junk(blocks:list[tuple[str,list[list[str]]|None]])->bool:
    tokens,share=page_words(blocks)
    return tokens>=JUNK_MIN_TOKENS and share<JUNK_WORDS

def useful_chars(blocks:list[tuple[str,list[list[str]]|None]])->int:#actual chars and not whitespace or control
    count=0
    for text,rows in blocks:
        for part in block_texts(text,rows):
            whitespace,control=count_chars(part)
            count+=len(part)-whitespace-control
    return count

def needs_ocr(page,blocks:list[tuple[str,list[list[str]]|None]])->bool:#little text and a picture, or broken text
    char_count=0
    whitespace_count=0
    control_char_count=0
    for text,rows in blocks:
        for part in block_texts(text,rows):
            part=part.strip()
            char_count+=len(part)
            whitespace,control=count_chars(part)
            whitespace_count+=whitespace
            control_char_count+=control
    if char_count<CHAR_COUNT_OCR_FLAG and page.get_images():
        return True
    if page.get_images() and is_junk(blocks):#a scanner put a broken text layer over the picture
        return True
    return control_char_count>(char_count-whitespace_count)*CONTROL_CHAR_RATIO_FILTER

def drop_ocr_headers(pages:list[list[tuple[str,list[list[str]]|None]]],scanned:list[int])->list[tuple[int,str]]:#headers of the scanned pages, found only among them
    texts=[]
    for index in scanned:
        page_texts=[]
        for text,rows in pages[index]:
            page_texts.append(text)
        texts.append(page_texts)
    texts,ocr_titles = drop_repeated_edges(texts)#we remove the headers from all the ocr scanned
    for index,paragraphs in zip(scanned,texts):#we stich them again
        temp_paragraphs=[]
        for paragraph in paragraphs:
            temp_paragraphs.append((paragraph,None))
        pages[index]=temp_paragraphs
    titles=[]
    for index,text in ocr_titles:
        titles.append((scanned[index],text))
    return titles

def restore_titles(pages:list[list[tuple[str,list[list[str]]|None]]],titles:list[tuple[int,str]])->None:#a header that never changes comes back once, on its first page
    kept_titles=[]
    restored=set()
    for page_index,text in sorted(titles,key=lambda title:title[0]):#we sort so that we correctly locate the first appearance
        if edge_key(text) in restored:#already found
            continue
        restored.add(edge_key(text))
        kept_titles.append((page_index,text))
    for page_index,text in reversed(kept_titles):
        pages[page_index].insert(0,(text,None))

def pages_text(pages:list[list[tuple[str,list[list[str]]|None]]],slides:bool,titles:dict[int,str],scanned:set[int])->str:
    words=get_words(pages)
    output=[]
    from_ocr=[]#if each part of the output was read by the ocr
    last_was_text=False
    for i,blocks in enumerate(pages):
        if slides:
            output.append(slide_heading(i+1,titles.get(i,"")))
            from_ocr.append(False)
            last_was_text=False
        for text,rows in blocks:
            if rows is None:
                text=fix_text_block(text,words)
                if last_was_text:#we search for broken pages
                    joined=join_broken_pages(output[-1],text,words)
                    if joined is not None:#we connect them
                        output[-1]=joined
                        from_ocr[-1]=from_ocr[-1] or i in scanned
                        continue
            else:
                clean=[]
                for row in rows:
                    clean_row=[]
                    for cell in row:
                        clean_row.append(fix_text_block(cell,words))
                    clean.append(clean_row)
                text=format_rows(clean)
            if text:
                output.append(text)
                from_ocr.append(i in scanned)
                if rows is None:#we appended text
                    last_was_text=True
                else:#we appanded table
                    last_was_text=False
    if scanned:#latin letters that look greek, only in what the ocr read
        greek=word_counts("\n\n".join(output))
        latin_text=[]
        for i in range(len(output)):
            if not from_ocr[i]:
                latin_text.append(output[i])
        latin=word_counts("\n\n".join(latin_text))#how the real text of the pdf writes its words
        for i in range(len(output)):
            if from_ocr[i]:
                output[i]=fix_lookalikes(output[i],greek,latin)
    return "\n\n".join(output)

def is_slides(file)->bool:
    landscape_counter=0
    for page in file:
        if page.rect.width>page.rect.height:
            landscape_counter+=1
    if landscape_counter>len(file)/2:#if most pages are landscape then its a slide
        return True
    return False

def drop_headers(pages:list[tuple[float,list[tuple[float,float,str,list[list[str]]|None]]]])->tuple[list[list[tuple[str,list[list[str]]|None]]],list[tuple[int,str]]]:
    marked=[]
    for height,blocks in pages:
        marked.append([(text,(text,rows),rows is None and on_edge(top,bottom,height)) for top,bottom,text,rows in blocks])#table cant be header
    edges=[[text for text,_,edge in blocks if edge] for blocks in marked]
    return drop_repeated(marked,edges)

def on_edge(top: float,bottom: float,height: float)->bool:
    return bottom<EDGE*height or top>(1-EDGE)*height

def page_tables(page,last:tuple[list[list[str]],float]|None)->tuple[list[tuple[tuple,list[list[str]]]],tuple[list[list[str]],float]|None]:
    height=page.rect.height
    tables=[]
    for table in page.find_tables(strategy="lines_strict").tables:
        rows=filled_rows(table)
        top=table.bbox[1]/height#percentage of the page
        if last is not None and top<TABLE_START and last[1]>TABLE_END and len(rows[0])==len(last[0][0]):#the table of this page is the continuation of a table in last page
            if rows[0]==last[0][0]:#if it repeats the header we skip it
                rows=rows[1:]
            last[0].extend(rows)
            tables.append((table.bbox,[]))
            last=(last[0],table.bbox[3]/height)
        elif is_table(rows):
            tables.append((table.bbox,rows))
            last=(rows,table.bbox[3]/height)
    if not tables:
        last=None
    return tables,last

def table_at(block,tables: list[tuple[tuple,list[list[str]]]])->int|None:#to avoid duplicates from tables and normal text parsing
    x=(block[0]+block[2])/2
    y=(block[1]+block[3])/2
    for index,(box_bounds,rows) in enumerate(tables):
        if box_bounds[0]<=x<=box_bounds[2] and box_bounds[1]<=y<=box_bounds[3]:#if its inside the table bounding box
            return index
    return None

def is_table(rows: list[list[str]])->bool:
    cells=[]
    for row in rows:
        for cell in row:
            cells.append(cell)
    empty=0
    for cell in cells:
        if not cell.strip():
            empty+=1
    return empty<len(cells)/2 and len(rows)>=2 and len(rows[0])>=2

def filled_rows(table)->list[list[str]]:
    rows=[]
    for row in table.extract():
        new_row=[]
        for cell in row:
            new_row.append(cell or "")
        rows.append(new_row)
    boxes=[]
    for row in table.rows:
        boxes.append(row.cells)
    for row_index,row_boxes in enumerate(boxes):
        for col_index,box in enumerate(row_boxes):
            if box is None:
                rows[row_index][col_index]=merging_cell((row_index,col_index),boxes,rows)
    return rows

def merging_cell(pos:tuple[int,int],boxes,rows:list[list[str]])->str:
    row_index,col_index=pos
    column=[]
    for row_boxes in boxes:#for every row bounding box
        if col_index<len(row_boxes) and row_boxes[col_index] is not None:#we keep those that are related to our merging cell
            column.append(row_boxes[col_index])
    row=[]
    for box in boxes[row_index]:
        if box is not None:#we keep the bounding boxes of the related row
            row.append(box)
    if not column or not row:#nothing to merge
        return ""
    narrow=min(column,key=lambda box:box[2]-box[0])#width
    low=min(row,key=lambda box:box[3]-box[1])#height
    x=(narrow[0]+narrow[2])/2#the middle of column col_index
    y=(low[1]+low[3])/2#the middle of row row_index
    for curr_row_index,row_boxes in enumerate(boxes):
        for curr_col_index,box in enumerate (row_boxes):
            if  box is not None and box[0]<=x<=box[2] and box[1]<=y<=box[3]:#if current box extends inside the one we want then its the merged one
                return rows[curr_row_index][curr_col_index]
    return ""

def add_headings(pages:list[list[tuple[str,list[list[str]]|None]]],bookmarks:list,slides:bool)->dict[int,str]:
    titles={}
    on_top=[0]*len(pages)#for multiple bookmarks in the same page
    found_before=[False]*len(pages)#a bookmark of the page was found in its text
    for level,title,page in bookmarks:
        page_index=page-1#-1 because bookmark counts from 1 and not 0
        title=" ".join(title.split())
        if not title or not 1<=page<=len(pages):#if page is not in pages then its outside link
            continue
        blocks=pages[page_index]
        found=find_title(blocks,title)
        if slides and page_index not in titles:
            if found is not None:
                index,written,rest=found
                title=written
                if rest:#if we have text we remove the title so we dont have duplicates
                    blocks[index]=(rest,None)
                else:
                    del blocks[index]
            titles[page_index]=title
        elif found is None:
            block=(heading(level,title),None)
            if found_before[page_index]:#if we already have a heading
                blocks.append(block)
            else:
                blocks.insert(on_top[page_index],block)
                on_top[page_index]+=1
        else:
            index,written,rest=found
            found_before[page_index]=True
            blocks[index]=(heading(level,written),None)
            if rest:
                blocks.insert(index+1,(rest,None))
    return titles

def find_title(blocks:list[tuple[str,list[list[str]]|None]],title:str)->tuple[int,str,str]|None:
    key=title.lower()
    for index,(text,rows) in enumerate(blocks):
        if rows is not None:#its a table
            continue
        flat=" ".join(text.split())#all the text in a single line
        if flat.lower()==key:
            return index,flat,""
        if flat.lower().startswith(key+" "):
            return index,flat[:len(key)],flat[len(key):].strip()
    return None

def is_suspicious(blocks)->bool:#greek of Windows-1253 read as latin
    texts=[]
    for _,_,text,rows in blocks:
        texts.extend(block_texts(text,rows))
    words=WORD.findall(" ".join(texts))
    if not words:
        return False
    suspicious_words=0
    for word in words:
        suspicious_char=0
        for c in word:
            if "\u00c0"<=c<="\u00ff":
                suspicious_char+=1
        if suspicious_char>len(word)/2:
            suspicious_words+=1
    return suspicious_words>len(words)*SUSPICIOUS_WORD_RATIO

def fix_suspicious_blocks(blocks):
    for i,block in enumerate(blocks):
        y0,y1,text,rows=block
        new_text=fix_suspicious_text(text)
        if rows is None:
            blocks[i]=y0,y1,new_text,None
        else:
            new_rows=[]
            for row in rows:
                new_cells=[]
                for cell in row:
                    new_cells.append(fix_suspicious_text(cell))
                new_rows.append(new_cells)
            blocks[i]=y0,y1,new_text,new_rows
