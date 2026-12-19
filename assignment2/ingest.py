#read each paper one page at a time

from __future__ import annotations

from itertools import groupby
from pathlib import Path
import re
import unicodedata

import pymupdf


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=[a-z])-[ \t]*\n(?=[a-z])", "", text)
    text = re.sub(r"[\ufffd\uf8f1-\uf8f3]+", " [math symbol] ", text)
    return " ".join(text.split())


def _blocks(page, key):
    #sorting by height would mix the two columns
    blocks = page.get_text("dict", flags=0)["blocks"]
    if key == "superstition2010" and page.number == 0:
        #put the abstract first on this page
        blocks.sort(key=lambda b: b["bbox"][1] >= 425)

    previous = None
    for block in blocks:
        x, y, _, bottom = block["bbox"]
        if x < 35 or y < 48 or y > page.rect.height - 48:
            continue
        lines = []
        for line in block["lines"]:
            parts = []
            for span in line["spans"]:
                font = span["font"]
                if font.startswith("Helvetica") and span["size"] < 9:
                    continue  #skip the labels on the axes
                text = span["text"]
                if font == "AdvP4C4E74":
                    #fix the missing minus sign in this font
                    text = text.replace("\ufffd", "−")
                parts.append(text)
            if value := "".join(parts).strip():
                lines.append(value)

        if not lines or (y > 710 and lines[0].isdigit() and len(lines) == 1):
            continue
        if lines[0].startswith(("PACS numbers:", "Corresponding Author:", "Received ")):
            continue
        #join headings and captions that wrap onto another line
        raw = "\n".join(lines)
        if previous:
            last, left, end = previous
            wrapped = re.match(
                r"^(?:(?:[IVX]+|[A-H]|\d)\.?\n[A-Z]|(?:FIG\.|Figure|Table) \d+[.:])", last
            )
            if wrapped and -2 < y - end < 4 and abs(left - x) < 140:
                previous = (last + "\n" + raw, left, bottom)
                continue
            yield last
        parts = re.split(r"\n(?=\d\.\d\n[A-Z]{2})|(?<=ACKNOWLEDGE)\n", raw)
        yield from parts[:-1]
        previous = (parts[-1], x, bottom)
    if previous:
        yield previous[0]


def _sections(page, key, state):
    blocks = list(_blocks(page, key))
    table = None
    for i, raw in enumerate(blocks):
        text = _clean(raw)
        if not text:
            continue

        #some tables have the title at the bottom
        if raw.startswith("LR\n") and i + 2 < len(blocks):
            if match := re.match(r"Table \d+:", blocks[i + 2]):
                table = match.group()[:-1]
        if caption := re.match(r"(Figure|FIG\.|Table|TABLE) (\d+|[IVX]+)[.:]", text):
            kind, number = caption.groups()
            label = ("Figure " if kind.lower().startswith("fig") else "Table ") + number
            yield label, text
            table = label if kind.lower() == "table" and table != label else None
            continue
        if table and (key in {"superstition2014", "warmup"} or len(text.split()) < 30):
            yield table, text
            if text.startswith("Notes."):
                table = None
            continue
        table = None

        if text.lower().startswith("abstract") or (
            key.startswith("bicep")
            and text.startswith("We report")
            and state[0] == "Front matter"
        ):
            state[0] = state[1] = "Abstract"
            text = re.sub(r"^(?i:abstract)\.?\s*", "", text)
        elif text.startswith("Keywords"):
            state[0] = state[1] = "Introduction"
            continue
        elif text.lower() == "references" or re.search(r"(?m)^\[1\] ", raw):
            state[0] = state[1] = "References"
            if text.lower() == "references":
                continue
        elif text.lower() in {
            "acknowledge",
            "acknowledgments",
            "note added",
            "general discussion",
            "meta-analysis",
        }:
            state[0] = state[1] = (
                "Acknowledgments" if text.lower().startswith("acknowledg") else text
            )
            continue
        elif re.fullmatch(r"Experiment \d+(?:: .+)?( Method)?", text) and len(text) < 70:
            state[0] = text.split(":")[0].split(" Method")[0]
            state[1] = text.replace(" Method", " / Method")
            continue
        elif text.lower() in {
            "method",
            "results and discussion",
            "analysis",
            "materials",
            "procedure",
            "participants",
            "differences from the original study",
            "contributions",
        }:
            state[1] = f"{state[0]} / {text}"
            continue
        elif re.match(r"^(?:[IVX]+\.|[\dA-Z](?:\.\d+)?)\n[A-Z]", raw) and len(text) < 95:
            state[0] = state[1] = text
            continue
        elif re.match(r"^(?:[A-H]|\d)\.\n[A-Z]", raw) and len(text) < 95:
            parent = state[1].split(". ")[0] if text[0].isdigit() else state[0].split(".")[0]
            state[1] = f"{parent.rstrip('1234567890.')}.{text}"
            continue
        if text:
            yield state[1], text


def _windows(text, limit=140):
    #try to end each passage at the end of a sentence
    words = text.split()
    start = 0
    while len(words) - start > limit:
        upper = min(start + limit, len(words) - 35)
        ends = [
            i for i in range(start + 1, upper + 1) if re.search(r'[.!?]["”)]?$', words[i - 1])
        ]
        stop = max((i for i in ends if i >= start + 85), default=upper)
        yield " ".join(words[start:stop])
        previous = [i for i in ends if stop - 25 <= i < stop - 5]
        start = min(previous) if previous and stop in ends else stop
    if start < len(words):
        yield " ".join(words[start:])


def chunks(pdf_path: Path, key: str) -> list[dict]:
    #start a new passage when the page or section changes
    result = []
    state = ["Front matter", "Front matter"]
    with pymupdf.open(pdf_path) as document:
        for page in document:
            seen = set()
            for section, group in groupby(_sections(page, key, state), key=lambda x: x[0]):
                body = " ".join(text for _, text in group)
                if not re.search(r"[a-zA-Z]{2}", body):
                    continue  #skip single plot symbols
                for text in _windows(body):
                    if (section, text) not in seen:
                        result.append(
                            {"page": page.number + 1, "section": section, "text": text}
                        )
                        seen.add((section, text))
    return result
