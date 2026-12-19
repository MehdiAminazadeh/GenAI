"""Compare the answers with two and five passages per paper"""

import argparse
import getpass
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from retrieval import A1, ROOT, build_index, get_pdfs, read, retrieve, save, sources

#use the same prompt and model as assignment 1
sys.path.insert(0, str(A1 / "src"))
import run_experiment as baseline

BASELINE = A1 / "runs/gemini_20261127T103954"
DEPTHS = (2, 5)


def cases(folder):
    papers, queries = sources()
    for k in DEPTHS:
        for pair in queries:
            path = folder / f"k{k}" / pair
            data = read(path / "retrieval.json")
            if data["pair"] != pair or data["k"] != k or data["query"] != queries[pair]:
                raise ValueError(f"{path} does not match the retrieval settings.")
            by_side = {p["side"][-1].upper(): p for p in papers if p["pair_id"] == pair}
            for side in ("A", "B"):
                hits = data["passages"][side]
                ids = {p["id"] for p in hits}
                if len(hits) != k or len(ids) != k or any(not x.startswith(side) for x in ids):
                    raise ValueError(f"Invalid passages in {path} for paper {side}.")
            yield path, data, by_side


def make_request(data, papers):
    settings = read(BASELINE / "manifest.json")
    args = SimpleNamespace(
        provider="gemini",
        model=settings["requested_model"],
        temperature=settings["temperature"],
        max_output_tokens=settings["max_output_tokens"],
        reasoning_effort=settings["reasoning_effort"],
    )
    texts = {}
    for side, source in papers.items():
        labels = []
        for hit in data["passages"][side]:
            labels.append(
                f"[{hit['id']}] PDF page {hit['page']} | {hit['section']}\n{hit['text']}"
            )
        texts[source["side"]] = {"title": source["title"], "text": "\n\n".join(labels)}
    request = baseline.build_request(A1, {"papers": texts}, "structured", args)
    instructions = (ROOT / "citations.txt").read_text(encoding="utf-8").strip()
    request["messages"][0]["content"] += "\n\n" + instructions
    return request


def prepare(folder):
    if any(folder.glob("k*/*/response.json")):
        raise ValueError("This run already contains responses. Choose another --run folder.")
    retrieve(folder, DEPTHS)
    for path, data, papers in cases(folder):
        save(path / "request.json", make_request(data, papers))


def original_answer(path):
    return baseline.extract_output(read(path / "response.json"))


def generate(folder):
    key = None
    for path, data, papers in cases(folder):
        request = read(path / "request.json")
        if request != make_request(data, papers):
            raise ValueError(f"Unexpected request in {path}. Prepare a fresh run.")
        response_file = path / "response.json"
        #skip the api call if we already have the answer
        if response_file.exists():
            response = read(response_file)
        else:
            if key is None:
                key = os.getenv("GEMINI_API_KEY") or getpass.getpass("Gemini API key: ").strip()
                if not key:
                    raise ValueError("Enter a Gemini API key to generate new responses.")
            else:
                time.sleep(8)
            response = baseline.call_api(request, key, timeout=120)
        try:
            output = baseline.extract_output(response)
            _, missing = check_citations(data, output)
        except (ValueError, KeyError, TypeError) as error:
            failed = path / f"invalid-{time.time_ns()}.json"
            save(failed, response)
            if response_file.exists():
                response_file.unlink()
            print(f"{path.name} | {error} | saved {failed.name}", file=sys.stderr)
            continue
        if not response_file.exists():
            save(response_file, response)
        save(path / "output.json", output)
        if missing:
            print(
                f"{path.parent.name}/{path.name} | {len(missing)} uncited sentence(s) in raw answer"
            )
        print(f"{path.parent.name} | {path.name} | {output['conflict_type']}", flush=True)
    if any(not (path / "response.json").exists() for path, _, _ in cases(folder)):
        raise ValueError(
            "Some answers failed validation. Check the invalid files and retry generate."
        )


def sentences(output):
    explanation = output["explanation"].strip()
    return re.split(r"(?<!et al\.)(?<!Fig\.)(?<!e\.g\.)(?<=[.!?])\s+", explanation)


def check_citations(data, output):
    passages = {p["id"] for hits in data["passages"].values() for p in hits}
    case = f"k{data['k']}/{data['pair']}"
    citations, missing = [], []
    for statement in sentences(output):
        ids = re.findall(r"\[([A-Z]\d+)\]", statement)
        #keep track of sentences with no citation
        if not ids and "[" not in statement:
            missing.append(statement)
            continue
        if not ids or not re.search(r"\[[AB]\d+\]\s*[.!?]?$", statement):
            raise ValueError(f"Invalid citation in {case}: {statement}")
        for label in ids:
            if label not in passages:
                raise ValueError(f"Unknown citation [{label}] in {case}.")
            citations.append(label)
    if {label[0] for label in citations} != {"A", "B"}:
        raise ValueError(f"{case} must cite both papers.")
    return len(citations), missing


def evaluate(folder):
    comparisons, first_hits = [], {}
    for path, data, papers in cases(folder):
        pair = data["pair"]
        if data["k"] == DEPTHS[0]:
            first_hits[pair] = data["passages"]
        elif any(first_hits[pair][s] != data["passages"][s][: DEPTHS[0]] for s in ("A", "B")):
            raise ValueError(f"The two rankings differ for {pair}.")
        if read(path / "request.json") != make_request(data, papers):
            raise ValueError(f"Prompt or passages changed in {path}.")
        output = read(path / "output.json")
        if output != original_answer(path):
            raise ValueError(f"Output differs from the original response in {path}.")
        count, missing = check_citations(data, output)

        #check the gold label after we get the answer
        gold = read(A1 / "gold" / f"{pair}.json")
        old = read(BASELINE / f"{pair}__structured.output.json")
        comparisons.append(
            {
                "pair": pair,
                "k": data["k"],
                "gold": gold["conflict_type"],
                "assignment1": old["conflict_type"],
                "rag": output["conflict_type"],
                "assignment1_claim": old["conflicting_claim"],
                "rag_claim": output["conflicting_claim"],
                "gold_claim": gold["conflicting_claim"],
                "citations": count,
                "sentences": len(sentences(output)),
                "uncited_sentences": missing,
                "cited_explanation": " ".join(s for s in sentences(output) if s not in missing),
                "evidence_a": gold["evidence_a"],
                "evidence_b": gold["evidence_b"],
            }
        )

    for k in DEPTHS:
        group = [c for c in comparisons if c["k"] == k]
        correct = sum(c["rag"] == c["gold"] for c in group)
        citations = sum(c["citations"] for c in group)
        total = sum(c["sentences"] for c in group)
        missing = sum(len(c["uncited_sentences"]) for c in group)
        print(
            f"k={k} | {correct}/3 exact types | {total - missing}/{total} sentences cited | {citations} citations"
        )
    save(folder / "comparison.json", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=["pdfs", "index", "retrieve", "generate", "evaluate", "all"]
    )
    parser.add_argument(
        "--run", type=Path, default=ROOT / "runs/local", help="Experiment folder"
    )
    parser.add_argument("--pdf-dir", type=Path, help="Folder containing the six original PDFs")
    args = parser.parse_args()
    if args.step == "pdfs":
        get_pdfs(sources()[0], args.pdf_dir)
        print("Verified six original PDFs.")
    if args.step in ("index", "all"):
        build_index()
    if args.step in ("retrieve", "all"):
        prepare(args.run)
    if args.step in ("generate", "all"):
        generate(args.run)
    if args.step in ("evaluate", "all"):
        evaluate(args.run)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        sys.exit(f"Error: {error}")
