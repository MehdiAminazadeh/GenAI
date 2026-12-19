# Assignment 2 – Finding where the papers disagree

I used the same three pairs of papers as in Assignment 1

I first gave Gemini two passages from each paper, then tried five to see what changed

## How to start

Use Python 3.11 and keep both assignment folders next to each other

If you have the ZIP, extract it and open a terminal in the folder with both assignments

If you use Git, start here

```bash
git clone https://github.com/MehdiAminazadeh/GenAI.git
cd GenAI
```

## Check the saved answers

You can check all six answers without a Gemini key

**Windows PowerShell**

```powershell
Set-Location assignment2
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe rag.py evaluate --run results
.\.venv\Scripts\python.exe -m unittest -v
```

**Linux Bash**

```bash
cd assignment2
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python rag.py evaluate --run results
.venv/bin/python -m unittest -v
```

Both runs matched one of the three conflict types

With two passages per paper, Gemini cited 7 of 9 sentences

With five passages per paper, Gemini cited all 9 sentences

## Run the experiment again

Stay in the same terminal

The ZIP includes the six PDFs in `assignment1/papers/pdfs`

If you cloned the repository, put the original PDFs there or let the program download them

If a download fails, copy that PDF from Assignment 1 and repeat the first command

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe rag.py pdfs
.\.venv\Scripts\python.exe rag.py index
.\.venv\Scripts\python.exe rag.py retrieve --run runs/trial1
.\.venv\Scripts\python.exe rag.py generate --run runs/trial1
.\.venv\Scripts\python.exe rag.py evaluate --run runs/trial1
```

**Linux Bash**

```bash
.venv/bin/python rag.py pdfs
.venv/bin/python rag.py index
.venv/bin/python rag.py retrieve --run runs/trial1
.venv/bin/python rag.py generate --run runs/trial1
.venv/bin/python rag.py evaluate --run runs/trial1
```

The first index run downloads MiniLM

You can stop after `retrieve` to read the prompts before sending them

When `generate` asks for your Gemini API key, paste the key and press Enter

You will not see the key while you type

The program sends six requests to Gemini 3.5 Flash Lite

If a run stops, repeat `generate` and `evaluate` with the same folder

For a new run, change `trial1` to `trial2` in all three commands

## Where to find the results

Open `results` for the answers in the report or `runs/trial1` for your own answers

The folders `k2` and `k5` tell you how many passages came from each paper

- `retrieval.json` shows the passages, sections and PDF pages
- `request.json` shows the prompt and the text sent to Gemini
- `response.json` contains the original reply
- `output.json` contains the claim, conflict type and explanation
- `comparison.json` compares the answers with Assignment 1 and lists the sentences without citations
- `results/citation_check.json` explains how well each passage supports the sentence that cites it
