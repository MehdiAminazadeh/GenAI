#keep a separate index for each paper

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import faiss
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
A1 = ROOT.parent / "assignment1"
CACHE = ROOT / "cache"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WEIGHTS = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch(path, url, expected):
    #check that we have the same file as before
    if path.exists():
        data = path.read_bytes()
    else:
        print(f"Downloading {path.name}")
        req = Request(url, headers={"User-Agent": "GenAI-assignment2/1.0"})
        with urlopen(req, timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(
            f"Unexpected file hash for {path.name}. Check the source version at {url}"
        )
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def sources():
    papers = read(A1 / "papers/manifest.json")
    queries = read(ROOT / "queries.json")
    wanted = {(pair, side) for pair in queries for side in ("paper_a", "paper_b")}
    found = {(paper["pair_id"], paper["side"]) for paper in papers}
    if len(queries) != 3 or len(papers) != 6 or found != wanted:
        raise ValueError("Expected three pairs with two distinct papers each.")
    return papers, queries


def get_pdfs(papers, pdf_dir=None):
    for paper in papers:
        name = paper["key"] + ".pdf"
        local = (pdf_dir or A1 / "papers/pdfs") / name
        url = local.resolve().as_uri() if local.is_file() else paper["url"]
        try:
            fetch(CACHE / "pdfs" / name, url, paper["pdf_sha256"])
        except OSError as error:
            raise OSError(
                f"Could not download {name}. Run 'python rag.py pdfs --pdf-dir PATH' "
                f"with the Assignment 1 PDF folder. Details: {error}"
            ) from None


class Encoder:
    def __init__(self):
        folder = CACHE / "model"
        for name, sha in WEIGHTS.items():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            fetch(folder / Path(name).name, url, sha)

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.model = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), 16):
            tokens = self.tokenizer.encode_batch(texts[start : start + 16])
            ids = np.array([t.ids for t in tokens], dtype=np.int64)
            mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            inputs = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }

            #leave out padding when taking the average
            hidden = self.model.run(None, inputs)[0]
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            vectors.append(pooled.astype(np.float32))
        result = np.vstack(vectors)
        faiss.normalize_L2(result)
        return result


def build_index():
    import pymupdf
    from ingest import chunks

    papers, _ = sources()
    get_pdfs(papers)
    encoder = Encoder()
    folder = CACHE / "index"
    for paper in papers:
        key = paper["key"]
        side = paper["side"][-1].upper()
        path = CACHE / "pdfs" / f"{key}.pdf"
        passages = chunks(path, key)
        with pymupdf.open(path) as doc:
            pages = len(doc)
        if {p["page"] for p in passages} != set(range(1, pages + 1)):
            raise ValueError(f"Check text extraction for {key}. One or more pages are missing.")
        for number, passage in enumerate(passages, 1):
            passage["id"] = f"{side}{number:03d}"
        vectors = encoder.encode([p["text"] for p in passages])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        save(folder / f"{key}.json", passages)
        (folder / f"{key}.faiss").write_bytes(faiss.serialize_index(index).tobytes())
        print(f"{key} | {pages} pages | {index.ntotal} passages")


def search(key, query_vector, count):
    folder = CACHE / "index"
    passages = read(folder / f"{key}.json")
    data = np.frombuffer((folder / f"{key}.faiss").read_bytes(), dtype=np.uint8)
    index = faiss.deserialize_index(data)
    if index.ntotal != len(passages):
        raise ValueError(f"Rebuild the index for {key}.")
    scores, ids = index.search(query_vector, index.ntotal)
    result = []
    for score, idx in zip(scores[0], ids[0]):
        passage = passages[idx]
        if passage["section"] in {"Front matter", "References", "Acknowledgments"}:
            continue
        result.append({**passage, "score": round(float(score), 6)})
        if len(result) == count:
            return result
    raise ValueError(f"Not enough passages for {key}.")


def retrieve(folder, depths):
    papers, queries = sources()
    encoder = Encoder()
    for pair, query in queries.items():
        vector = encoder.encode([query])
        hits = {}
        for paper in papers:
            if paper["pair_id"] == pair:
                side = paper["side"][-1].upper()
                hits[side] = search(paper["key"], vector, max(depths))

        #use the same ranking for both runs
        for k in depths:
            case = {"pair": pair, "k": k, "query": query}
            case["passages"] = {side: hits[side][:k] for side in ("A", "B")}
            save(folder / f"k{k}" / pair / "retrieval.json", case)
            print(f"{pair} | {k} passages per paper")
