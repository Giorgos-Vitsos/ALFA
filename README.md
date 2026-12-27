<p align="center">
  <img src="assets/logo.svg" alt="ALFA" width="360">
</p>
<p align="center">
  <em>Ask Local Files Anything: search everything on your computer by asking a question, in Greek or English</em>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-6366F1" alt="Python 3.12">
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-6366F1" alt="Linux and WSL2">
  <img src="https://img.shields.io/badge/runs-100%25%20locally-6366F1" alt="Runs 100% locally">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-AGPL--3.0-6366F1" alt="Licence AGPL-3.0"></a>
</p>

---

**Quick start**: [try it on the example files](#example)

**All settings**: [`configs/example.yaml`](configs/example.yaml)

---

ALFA reads the files in your folders and finds the ones that answer your question, with the exact piece of text. It can also write the answer in words, and show which file says what. It works on your own computer: no file and no question leaves it.

![A question in greeklish, answered from a scanned page in Greek](assets/demo.png)

The key features are:

- **Private**: everything runs locally, and no model is downloaded unless you do it.
- **Reads almost everything**: more than 100 file types. PDF, Word, PowerPoint, Excel, OpenDocument, HTML, Markdown, EPUB, e-mail, notebooks, CSV, source code, and files inside archives.
- **Reads pictures too**: scanned pages and images, with OCR.
- **Answers in words**: a small LLM on your computer writes the answer from the files it found, with the source of every sentence. It remembers your previous questions.
- **Searches in three ways**: by words (BM25), by meaning (embeddings), or both together (hybrid). A reranker then puts the best results in order.
- **Made for Greek**: with or without accents, in greeklish, with typos. A Greek question can find an English file.
- **Keeps the structure**: it cuts documents by section, tables by rows with their headers, and code by function.
- **Does not repeat work**: files that did not change are not read again.
- **Runs without a graphics card**: the search by words needs no model at all.

## Requirements

- Linux, or Windows with WSL2. Python 3.12 or newer. Tested on Ubuntu 24.04 with Python 3.12.
- [Tesseract](https://github.com/tesseract-ocr/tesseract), only for scanned pages and images.
- An NVIDIA graphics card, only if you want the reranker and the answers to be fast. Search, reranker and LLM together needed about 8 GB of graphics memory, on an RTX 2080.

ALFA stands on the shoulders of giants:

- [PyMuPDF](https://github.com/pymupdf/PyMuPDF) and [Tesseract](https://github.com/tesseract-ocr/tesseract) for PDF files and scanned pages.
- [Sentence Transformers](https://www.sbert.net) for the models.
- [tree-sitter](https://tree-sitter.github.io) for the source code.
- [libarchive](https://www.libarchive.org) for the archives.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the LLM that writes the answer.

## Installation

```bash
sudo apt install python3-venv tesseract-ocr tesseract-ocr-ell libarchive-dev

git clone https://github.com/Giorgos-Vitsos/ALFA.git
cd ALFA
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The libraries need about 8 GB of disk, mostly PyTorch with CUDA. In every new terminal, run `source .venv/bin/activate` again before you use `alfa`.

<details>
<summary>Without an NVIDIA card...</summary>

Run this before the last command, to get the much smaller CPU version of PyTorch:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

</details>

<details>
<summary>Without Tesseract...</summary>

Skip `tesseract-ocr` and `tesseract-ocr-ell`, and put this in your yaml. Images and scanned pages are then not read.

```yaml
ocr:
  engine: none
```

</details>

## Example

The folder `examples/` is a small copy of what a real computer has, in Greek and English: code and slides from my own projects, a log of my Wi-Fi, course notes, an internet contract, expenses in Excel, a scanned announcement, a receipt, an e-mail and a zip. The personal documents are made up or have no personal details.

### Read it

```bash
alfa ingest configs/quickstart.yaml
alfa chunk  configs/quickstart.yaml
alfa index  configs/quickstart.yaml
```

The first `chunk` downloads the grammars for source code (about 23 MB).

### Search by words

This needs no model and no graphics card:

```bash
alfa search configs/quickstart.yaml "pet cabin" --mode bm25 --no-rerank
```

### Search by meaning

Download the two models once, about 1.2 GB each:

```bash
hf download jinaai/jina-embeddings-v5-text-small-retrieval
hf download Qwen/Qwen3-Reranker-0.6B
```

Make the vectors, and ask:

```bash
alfa embed  configs/quickstart.yaml
alfa search configs/quickstart.yaml "how does the player change lane" -n 3
```

```
1. 0.0328 projects/mobile-game/PlayerMovement.cs#0-3154  [B1 D1 R6.17]
2. 0.0310 old_projects.zip/old_projects/ideas.txt#0-171  [B4 D5 R-6.54]
3. 0.0159 projects/camera-man/camera-man-slides.pptx#390-589  [B- D3 R-6.63]
files: projects/mobile-game/PlayerMovement.cs, old_projects.zip/old_projects/ideas.txt, projects/camera-man/camera-man-slides.pptx
```

The first result is the right C# file. The second one is inside a zip.

<details>
<summary>What the numbers mean...</summary>

Each line is a chunk: its file, and the position of the text in it. In the brackets:

- `B` is its place in the search by words.
- `D` is its place in the search by meaning.
- `R` is the score of the reranker, which decides the order.

</details>

**Without a graphics card** the reranker is too slow, so add `--no-rerank`.

### Ask more

| Question | What it finds |
| --- | --- |
| `how often does the cat take her pill` | a line in Greek, in the notes |
| `ti wra anavei i thermansi` | the hours of the heating, in a scanned page |
| `what happens if I cancel the internet before two years` | the right paragraph of the contract, in a PDF |
| `what time did I pay the vet` | the time, in a picture of a Greek receipt |

Add `--text` to see the text of each result.

Loading the models takes 10-15 seconds, and each question then needs 1-1.5 seconds (on an RTX 2080). To ask many questions without loading them again, leave out the question and ALFA keeps asking for one:

```bash
alfa search configs/quickstart.yaml
```

### Get an answer

Until now ALFA shows you the files. It can also write the answer in words, with a small LLM that runs on your computer. The LLM is a separate program, the server of [llama.cpp](https://github.com/ggml-org/llama.cpp). ALFA sends it your question and the pieces of the files it found, and nothing goes to the internet.

Download the server (about 840 MB, 1.1 GB unpacked) and the model (about 3 GB), once:

```bash
mkdir -p ~/llm && cd ~/llm
wget https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz
wget https://github.com/ggml-org/llama.cpp/releases/download/b13435/cudart-llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz
tar xzf llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz
tar xzf cudart-llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz --strip-components=1 -C llama-b13435
hf download ggml-org/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir ~/llm/models
```

Start the server in a second terminal, and leave it open:

```bash
cd ~/llm/llama-b13435
LD_LIBRARY_PATH=. ./llama-server -m ~/llm/models/Qwen3.5-4B-Q4_K_M.gguf -c 16384 -np 1 --reasoning off --port 8080
```

The very first start took about 3 minutes on an RTX 2080, the next ones are much faster. It is ready when it says it is listening.

Tell ALFA where the server is, at the end of `configs/quickstart.yaml`:

```yaml
llm:
  provider: server
  base_url: http://localhost:8080/v1
  model: qwen
```

And ask, in the first terminal:

```bash
alfa ask configs/quickstart.yaml
```

```
> what happens if I cancel the internet before two years
If you cancel the internet agreement before the 24 months (two years) are up, the following applies [1]:

*   **Notice:** You must give 30 days of written notice [1].
*   **Fee:** You will be charged one third of the monthly fees that remain for the duration of the contract [1].

Sources:
[1] home/internet_contract.pdf
[2] home/wifi-loss-log.csv  (not cited)
search 2977 ms, answer 4.5 s

> and how much does it cost per month?
*   **First 12 months:** 29.90 euros [1]
*   **After the first 12 months:** 36.90 euros [1]
...
```

Each `[1]` says which file the sentence comes from. `(not cited)` is a file that was found but not used. The second question has no subject, but ALFA remembers the last two questions, so it knows it is about the internet. Type `/clear` to start a new conversation, and ctrl+d to stop. A question in Greek or greeklish gets an answer in Greek.

To ask one question and stop, give it in the command: `alfa ask configs/quickstart.yaml "ti wra anavei i thermansi"`.

<details>
<summary>Without a graphics card, or with another LLM...</summary>

- **Without an NVIDIA card**: download `llama-b13435-bin-ubuntu-x64.tar.gz` from the same page instead of the two files above, and start it without `LD_LIBRARY_PATH=.`. It works, but the answers are much slower.
- **Without an LLM**: leave out the `llm` part of the yaml. `alfa ask` then shows only the sources.
- **Another program**: anything that speaks the OpenAI API, for example Ollama with `base_url: http://localhost:11434/v1` and its model name in `model`.
- **An online service**: only if you choose it. Put the key in a variable of your terminal, and its name in `api_key_env`. Then your question and the pieces of your files leave your computer.

All the settings of the answer are in the `llm` and `context` parts of [`configs/example.yaml`](configs/example.yaml).

</details>

## Use it on your own files

1. Copy `configs/quickstart.yaml` to `configs/my.yaml`.
2. Change `roots` to your folders, and `data/quickstart` to `data/my` everywhere in the file.
3. See what it would read, without changing anything: `alfa scan ~/Documents`
4. Run the same commands with your file: `ingest`, `chunk`, `index`, `embed`, `search` or `ask`.

Every setting is explained in [`configs/example.yaml`](configs/example.yaml), with its default. Your yaml needs only the ones you change.

<details>
<summary>Common changes...</summary>

No graphics card: the search is still by words and by meaning, without the slow last step.

```yaml
retrieval:
  retriever: hybrid
  rerank: false
```

Search only by words. It needs no model, so you can skip `embed`.

```yaml
retrieval:
  retriever: bm25
  rerank: false
```

</details>

<details>
<summary>What to run again after a change...</summary>

Each command reads what the one before it wrote: `ingest` → `chunk` → `index` and `embed` → `search`. So after a change, run the first command that it affects and the ones after it.

| You changed | Run again |
| --- | --- |
| your files, or the `corpus` settings | `ingest`, `chunk`, `index`, `embed` |
| `ocr` | the same, but `ingest` with `--rebuild` |
| `chunking` | `chunk`, `index`, `embed` |
| the embedding model, or `embedding_max_tokens` | `embed` |
| a path | the command that writes there, and the ones after it |
| anything else | nothing |

</details>

<details>
<summary>All the commands...</summary>

Every command is `alfa COMMAND CONFIG`, and `--help` shows its options.

| Command | What it does |
| --- | --- |
| `scan` | counts the files it would read (it takes a folder, not a yaml) |
| `ingest` | reads the files into text |
| `chunk` | cuts the text into chunks |
| `index` | builds the index for the search by words |
| `embed` | makes the vectors for the search by meaning |
| `sizes` | shows how much space the saved text, index and vectors take |
| `search "QUESTION"` | searches; without a question it keeps asking for one |
| `ask "QUESTION"` | answers in words with the LLM; without a question it keeps asking for one |
| `show FILE` | prints the text of a file, as it was read |
| `label` | asks you for questions and their answers, to measure the search with |
| `eval` | searches those questions in every way, and with plain `grep` to compare, and shows how often the right text and the right file were found |
| `tune` | tries other settings on part of those questions, for example `--pool-size 20 50`, to choose the best |
| `compare RESULTS` | reads the csv of `eval` and shows which way of searching is better, `--metric file-mrr` also against `grep`, `--base OLD` shows what changed from an older csv |
| `failures RESULTS` | reads the same csv and shows where the right text was lost, `--list` also prints which questions |
| `times RESULTS` | reads the same csv and shows how long every stage of the search takes |
| `freeze`, `verify` | save the list of files, and check later that none changed |

| Option of `search` | What it does |
| --- | --- |
| `--mode bm25` / `dense` / `hybrid` | by words, by meaning, or both |
| `--no-rerank` | skips the reranker, much faster |
| `-n 10` | how many results |
| `--text` | prints the text of each result |

</details>

## How it works

```mermaid
flowchart LR
    A[Folders] --> B[Read<br/>text, tables, OCR]
    B --> C[Chunk<br/>by structure]
    C --> D[BM25 index]
    C --> E[Vectors]
    Q([Question]) --> D
    Q --> E
    D --> F[Hybrid<br/>RRF]
    E --> F
    F --> G[Reranker]
    G --> R([Best chunks<br/>and files])
    R --> L[LLM]
    Q --> L
    L --> S([Answer<br/>with sources])
```

| Folder | Contents |
| --- | --- |
| `src/rag_fs/ingest` | finding and reading files, OCR, archives, chunking |
| `src/rag_fs/index` | tokenizer, greeklish, typos, BM25, embeddings |
| `src/rag_fs/retrieve` | hybrid search, reranker, retriever |
| `src/rag_fs/generate` | the sources for the LLM, the prompt, the LLM client, citations, memory, the answer |
| `src/rag_fs/eval` | the questions, the metrics, comparing the ways to search, trying settings |
| `tests` | the tests, in the same folders as `src/rag_fs` |

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -n 8
```

More than 4,000 tests. They use small generated files and fake models, so they need no graphics card and no model.

## Licence

Copyright (C) 2026 Giorgos Vitsos.

ALFA is open source, under the [GNU Affero General Public License v3.0](LICENSE). You can use it, change it and share it. If you share your own version, or let others use it over a network, you must give them its source code too, under the same licence.

The models and llama.cpp are not part of this repository and have their own licences. You can use others by changing the yaml.

| Model | Licence |
| --- | --- |
| [`jina-embeddings-v5-text-small-retrieval`](https://huggingface.co/jinaai/jina-embeddings-v5-text-small-retrieval) | CC BY-NC, **non-commercial** use only |
| [`Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Apache 2.0 |
| [`Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) ([GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)) | Apache 2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |

The word lists in [`src/rag_fs/index/wordlists`](src/rag_fs/index/wordlists) come from [FrequencyWords](https://github.com/hermitdave/FrequencyWords), under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They help ALFA read greeklish.

## About

ALFA is the diploma thesis of Giorgos Vitsos, "RAG over a Local File System", at the [Computer Science Department of the University of Crete](https://www.csd.uoc.gr), supervised by Prof. Yannis Tzitzikas.
