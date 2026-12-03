"""Download verified PDFs or recreate the fixed abstract inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "papers" / "pdfs")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract-inputs", action="store_true")
    args = parser.parse_args()
    # use the recorded paper versions and source hashes
    sources = json.loads(
        (ROOT / "papers" / "manifest.json").read_text(encoding="utf-8")
    )
    args.pdf_dir.mkdir(parents=True, exist_ok=True)

    pairs = {}

    for source in sources:
        pdf = args.pdf_dir / (source["key"] + ".pdf")
        if not pdf.exists():
            if not args.download:
                raise FileNotFoundError(
                    f"Missing {pdf}. Use --download or select the existing PDF directory."
                )
            request = urllib.request.Request(
                source["url"], headers={"User-Agent": "Assignment1Research/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if not data.startswith(b"%PDF") or sha(data) != source["pdf_sha256"]:
                raise ValueError(
                    f"Downloaded PDF differs from the reviewed version: {source['key']}"
                )
            pdf.write_bytes(data)

        # reject a different paper version before extracting its text
        if sha(pdf.read_bytes()) != source["pdf_sha256"]:
            raise ValueError(f"PDF hash mismatch: {pdf}")
        if args.extract_inputs:
            try:
                import pymupdf
            except ImportError:
                raise SystemExit(
                    "Install requirements-papers.txt to extract abstracts."
                ) from None
            with pymupdf.open(pdf) as document:
                raw = document[source["page"] - 1].get_text()
            start = raw.index(source["start"])
            end = raw.index(source["end"], start)
            abstract = raw[start:end]

            # repair pdf line breaks while preserving the original wording
            abstract = unicodedata.normalize("NFKC", abstract)
            abstract = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", abstract)
            abstract = re.sub(r"\s+", " ", abstract).strip()
            if source["key"] == "radam":
                abstract = re.sub(r"\.1$", ".", abstract)
            if source["key"] == "warmup":
                abstract = abstract.replace("rule-ofthumb", "rule-of-thumb")
            if source["key"] == "bicepplanck2015v2":
                abstract = abstract.replace("mapbased", "map-based")
            if sha((abstract + "\n").encode()) != source["abstract_sha256"]:
                raise ValueError(
                    f"Abstract extraction changed: {source['key']}. Review the PDF and extraction version."
                )
            pair = pairs.setdefault(
                source["pair_id"],
                {"pair_id": source["pair_id"], "input_scope": "PDF abstracts only"},
            )
            pair[source["side"]] = {
                "title": source["title"],
                "year": source["year"],
                "text": abstract,
            }
        print(f"Verified {source['key']}")

    # keep existing experiment inputs unchanged
    for pair_id, pair in pairs.items():
        target = ROOT / "inputs" / (pair_id + ".json")
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if existing != pair:
                raise ValueError(
                    f"Existing input differs: {target}. Preserve prior experiments before making changes."
                )
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(pair, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(f"Verified fixed input {pair_id}")


if __name__ == "__main__":
    main()
