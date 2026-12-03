"""Run prompt strategies against paper pairs and save JSON responses."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = {
    "openai": "https://api.openai.com/v1/responses",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
}
STRATEGIES = ("direct", "structured")
EVALUATION_FIELDS = (
    "pair_id",
    "strategy",
    "predicted_type",
    "gold_type",
    "type_match",
    "claim_match",
    "explanation_score",
    "notes",
    "status",
)
CATEGORIES = (
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
)
SCHEMA = {
    "type": "object",
    "properties": {
        "conflicting_claim": {"type": "string"},
        "conflict_type": {"type": "string", "enum": list(CATEGORIES)},
        "explanation": {"type": "string"},
    },
    "required": ["conflicting_claim", "conflict_type", "explanation"],
    "additionalProperties": False,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def validate_output(value: dict) -> list[str]:
    """Reject invalid schemas, but retain prose with format warnings."""
    if not isinstance(value, dict) or set(value) != set(SCHEMA["required"]):
        raise ValueError("Output must contain exactly the three required fields.")
    if any(not isinstance(item, str) or not item.strip() for item in value.values()):
        raise ValueError("Every output field must contain a nonempty string.")
    if value["conflict_type"] not in CATEGORIES:
        raise ValueError("Output contains an unknown conflict category.")

    # check sentence counts approximately and leave final judgment to the reader
    text = re.sub(
        r"\b(?:e\.g|i\.e|et al|fig|eq|dr|mr|mrs|prof|vs)\.",
        lambda match: match.group().replace(".", ""),
        value["explanation"].strip(),
        flags=re.IGNORECASE,
    )
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    warnings = []
    if not 2 <= len(sentences) <= 4:
        warnings.append(
            "Approximate sentence count falls outside two to four; review manually."
        )
    return warnings


def load_pairs(root: Path) -> list[dict]:
    # load the fixed paper texts used by both strategies
    inputs = sorted((root / "inputs").glob("*.json"))
    if len(inputs) != 3:
        raise ValueError(f"Expected three input files; found {len(inputs)}.")
    pairs = []
    for path in inputs:
        pair_id = path.stem
        if not re.fullmatch(r"[A-Za-z0-9_-]+", pair_id):
            raise ValueError(f"Unsafe pair identifier: {pair_id}")
        value = load_json(path)
        clean = {}
        for side in ("paper_a", "paper_b"):
            paper = value.get(side)
            if not isinstance(paper, dict):
                raise ValueError(f"{pair_id}: {side} must be an object.")
            clean[side] = {}
            for field in ("title", "text"):
                if not isinstance(paper.get(field), str) or not paper[field].strip():
                    raise ValueError(f"{pair_id}: {side}.{field} must contain text.")
                clean[side][field] = paper[field]

        gold_path = root / "gold" / f"{pair_id}.json"
        gold = load_json(gold_path)
        if (
            gold.get("pair_id") != pair_id
            or gold.get("conflict_type") not in CATEGORIES
        ):
            raise ValueError(f"{pair_id}: invalid gold identifier or category.")
        pairs.append(
            {
                "pair_id": pair_id,
                "papers": clean,
                "input_sha256": digest(path.read_bytes()),
                "gold_sha256": digest(gold_path.read_bytes()),
            }
        )
    return pairs


def build_request(root: Path, pair: dict, strategy: str, args) -> dict:
    # combine the shared instructions with one prompting strategy
    common = (root / "prompts" / "common.txt").read_text(encoding="utf-8")
    instruction = (root / "prompts" / f"{strategy}.txt").read_text(encoding="utf-8")

    # send only the paper texts and keep the gold answers out of the request
    papers = pair["papers"]
    text = json.dumps(
        {"Paper A": papers["paper_a"], "Paper B": papers["paper_b"]},
        ensure_ascii=False,
        indent=2,
    )

    if getattr(args, "provider", "openai") == "gemini":
        request = {
            "model": args.model,
            "messages": [
                {
                    "role": "system",
                    "content": common.strip() + "\n\n" + instruction.strip(),
                },
                {"role": "user", "content": text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "scientific_conflict",
                    "strict": True,
                    "schema": SCHEMA,
                },
            },
            "max_tokens": args.max_output_tokens,
        }
        if args.temperature is not None:
            request["temperature"] = args.temperature
        if args.reasoning_effort is not None:
            request["reasoning_effort"] = args.reasoning_effort
        return request
    request = {
        "model": args.model,
        "instructions": common.strip() + "\n\n" + instruction.strip(),
        "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "scientific_conflict",
                "strict": True,
                "schema": SCHEMA,
            }
        },
        "max_output_tokens": args.max_output_tokens,
        "store": False,
    }
    if args.temperature is not None:
        request["temperature"] = args.temperature
    if args.reasoning_effort is not None:
        request["reasoning"] = {"effort": args.reasoning_effort}
    return request


def call_api(request: dict, key: str, timeout: int) -> dict:
    # send the prompt and paper texts to the selected api
    data = json.dumps(request, ensure_ascii=False).encode("utf-8")
    http_request = urllib.request.Request(
        ENDPOINTS["gemini" if "messages" in request else "openai"],
        data=data,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(http_request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        # remove the key from any error text before saving or printing it
        body = error.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
        raise RuntimeError(f"API HTTP {error.code}: {body[:4000]}") from None
    except urllib.error.URLError as error:
        raise RuntimeError(f"API connection failed: {error.reason}") from None


def extract_output(response: dict) -> dict:
    # check that the model finished before parsing its json answer
    if "choices" in response:
        choices = response["choices"]
        if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
            raise ValueError(
                "Gemini response is incomplete or contains an unexpected choice count."
            )
        message = choices[0].get("message", {})
        if message.get("refusal"):
            raise ValueError("The model refused the request.")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError("Gemini response has no text content.")
        result = json.loads(content)
        validate_output(result)
        return result
    if response.get("status") != "completed":
        raise ValueError(
            f"API response status: {response.get('status')}; details: {response.get('incomplete_details')}"
        )
    texts = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "refusal":
                raise ValueError("The model refused the request.")
            if content.get("type") == "output_text":
                texts.append(content["text"])
    if len(texts) != 1:
        raise ValueError(f"Expected one output text; found {len(texts)}.")
    result = json.loads(texts[0])
    validate_output(result)
    return result


def run(args, requester=call_api) -> tuple[Path, bool]:
    root = args.root.resolve()
    pairs = load_pairs(root)
    provider = getattr(args, "provider", "openai")
    if provider not in ENDPOINTS:
        raise ValueError("Unknown API provider.")

    key_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    key = os.environ.get(key_name, "")
    delay = getattr(args, "request_delay", None)
    delay = (8.0 if provider == "gemini" else 0.0) if delay is None else delay
    if delay < 0:
        raise ValueError("Request delay cannot be negative.")
    if not args.dry_run and not key:
        raise ValueError(f"Set {key_name} before running live experiments.")

    # keep each experiment in a separate folder
    run_id = (
        args.run_id
        or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError(
            "Run identifiers may contain letters, digits, underscores, and hyphens."
        )
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    # record the settings and file hashes needed to verify this run
    manifest = {
        "run_id": run_id,
        "started_at_utc": now(),
        "mode": "dry_run" if args.dry_run else "live_api",
        "provider": provider,
        "endpoint": ENDPOINTS[provider],
        "request_delay_seconds": delay,
        "requested_model": args.model,
        "temperature": args.temperature,
        "temperature_note": "API default"
        if args.temperature is None
        else "explicit setting",
        "reasoning_effort": args.reasoning_effort,
        "max_output_tokens": args.max_output_tokens,
        "retries": 0,
        "pairs": [
            {key: value for key, value in pair.items() if key != "papers"}
            for pair in pairs
        ],
        "strategies": list(STRATEGIES),
        "prompt_sha256": {
            name: digest((root / "prompts" / name).read_bytes())
            for name in ("common.txt", "direct.txt", "structured.txt")
        },
        "records": [],
    }
    write_json(run_dir / "manifest.json", manifest)

    failed = False

    # run both strategies for each of the three paper pairs
    for pair in pairs:
        if failed:
            break
        for strategy in STRATEGIES:
            if failed:
                break
            if manifest["records"] and not args.dry_run and delay:
                time.sleep(delay)
            prefix = f"{pair['pair_id']}__{strategy}"
            request = build_request(root, pair, strategy, args)
            request_path = run_dir / f"{prefix}.request.json"
            write_json(request_path, request)
            record = {
                "pair_id": pair["pair_id"],
                "strategy": strategy,
                "request_file": request_path.name,
                "request_sha256": digest(request_path.read_bytes()),
                "input_sha256": pair["input_sha256"],
                "gold_sha256": pair["gold_sha256"],
                "started_at_utc": now(),
            }
            try:
                if args.dry_run:
                    record["status"] = "prepared"
                else:
                    response = requester(request, key, args.timeout)

                    # save the raw response before extracting the three answer fields
                    raw_path = run_dir / f"{prefix}.response.json"
                    write_json(raw_path, response)
                    record.update(
                        {
                            "response_file": raw_path.name,
                            "response_sha256": digest(raw_path.read_bytes()),
                            "response_id": response.get("id"),
                            "resolved_model": response.get("model"),
                            "usage": response.get("usage"),
                        }
                    )

                    result = extract_output(response)
                    output_path = run_dir / f"{prefix}.output.json"
                    write_json(output_path, result)
                    record.update(
                        {
                            "status": "completed",
                            "output_file": output_path.name,
                            "output_sha256": digest(output_path.read_bytes()),
                            "format_warnings": validate_output(result),
                        }
                    )
            except Exception as error:
                # stop after an error and retain the details for this case
                failed = True
                record.update(
                    {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error).replace(key, "[REDACTED]")
                        if key
                        else str(error),
                    }
                )
            record["finished_at_utc"] = now()
            manifest["records"].append(record)
            write_json(run_dir / "manifest.json", manifest)
            print(f"{prefix}: {record['status']}", flush=True)
            if record["status"] == "failed":
                print(record["error"], file=sys.stderr, flush=True)

    manifest["finished_at_utc"] = now()
    manifest["status"] = (
        "failed" if failed else ("prepared" if args.dry_run else "completed")
    )
    write_json(run_dir / "manifest.json", manifest)
    evaluate(root, run_dir)
    return run_dir, not failed


def evaluate(root: Path, run_dir: Path) -> list[dict]:
    """Create scoring rows while preserving existing manual assessments."""
    manifest = load_json(run_dir / "manifest.json")
    pairs = load_pairs(root)
    records = {
        (record["pair_id"], record["strategy"]): record
        for record in manifest["records"]
    }
    csv_path = run_dir / "evaluation.csv"

    # preserve scores and notes entered during manual evaluation
    previous = {}
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            previous = {
                (row["pair_id"], row["strategy"]): row for row in csv.DictReader(handle)
            }
    rows = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        gold = load_json(root / "gold" / f"{pair_id}.json")
        for strategy in STRATEGIES:
            record = records.get((pair_id, strategy), {})
            for field in ("input_sha256", "gold_sha256"):
                if record.get(field, pair[field]) != pair[field]:
                    raise ValueError(f"Source changed: {pair_id}/{field}")
            row = dict.fromkeys(EVALUATION_FIELDS, "")
            row.update(
                {
                    "pair_id": pair_id,
                    "strategy": strategy,
                    "gold_type": gold["conflict_type"],
                    "status": "pending",
                }
            )
            if record.get("status") == "completed":
                output_path = run_dir / record["output_file"]
                if digest(output_path.read_bytes()) != record["output_sha256"]:
                    raise ValueError(f"Run artifact changed: {output_path.name}")
                result = load_json(output_path)
                validate_output(result)
                row.update(
                    {
                        "predicted_type": result["conflict_type"],
                        "type_match": "yes"
                        if result["conflict_type"] == gold["conflict_type"]
                        else "no",
                        "status": "needs_manual_evaluation",
                    }
                )
                old = previous.get((pair_id, strategy), {})
                if old.get("predicted_type") == row["predicted_type"]:
                    for field in ("claim_match", "explanation_score", "notes"):
                        row[field] = old.get(field, "")
                if row["claim_match"] in ("yes", "partial", "no") and row[
                    "explanation_score"
                ] in ("1", "2", "3", "4", "5"):
                    row["status"] = "evaluated"
            elif record.get("status") == "failed":
                row.update(
                    {
                        "status": "failed",
                        "notes": record.get("error", "Experiment failed."),
                    }
                )
            rows.append(row)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVALUATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def verify(root: Path, run_dir: Path) -> dict:
    manifest = load_json(run_dir / "manifest.json")
    if manifest.get("mode") != "live_api" or manifest.get("status") != "completed":
        raise ValueError("Verification requires a completed live API run.")
    pairs = load_pairs(root)
    expected = {
        (pair["pair_id"], strategy) for pair in pairs for strategy in STRATEGIES
    }
    records = manifest["records"]
    found = {(record["pair_id"], record["strategy"]) for record in records}
    if found != expected or len(records) != len(expected):
        raise ValueError("The run does not contain exactly six expected records.")
    for name, expected_hash in manifest["prompt_sha256"].items():
        if digest((root / "prompts" / name).read_bytes()) != expected_hash:
            raise ValueError(f"Prompt changed since this run: {name}")

    # verify all saved responses before counting category matches
    requests = {}
    exact = 0
    rows = []
    for record in records:
        pair_id, strategy = record["pair_id"], record["strategy"]
        pair = next(pair for pair in pairs if pair["pair_id"] == pair_id)
        if record["status"] != "completed":
            raise ValueError(f"Incomplete result: {pair_id}/{strategy}")
        for field in ("input_sha256", "gold_sha256"):
            if record[field] != pair[field]:
                raise ValueError(f"Source changed: {pair_id}/{field}")
        for kind in ("request", "response", "output"):
            if (
                digest((run_dir / record[f"{kind}_file"]).read_bytes())
                != record[f"{kind}_sha256"]
            ):
                raise ValueError(f"Run artifact changed: {record[f'{kind}_file']}")
        request = load_json(run_dir / record["request_file"])
        paper_input = request.get("input")
        if paper_input is None:
            paper_input = [
                message for message in request["messages"] if message["role"] == "user"
            ]
        requests.setdefault(pair_id, []).append(paper_input)
        result = load_json(run_dir / record["output_file"])
        validate_output(result)
        raw_result = extract_output(load_json(run_dir / record["response_file"]))
        if result != raw_result:
            raise ValueError(f"Output differs from raw response: {pair_id}/{strategy}")
        gold = load_json(root / "gold" / f"{pair_id}.json")
        match = result["conflict_type"] == gold["conflict_type"]
        exact += int(match)
        rows.append(
            {
                "pair_id": pair_id,
                "strategy": strategy,
                "gold_type": gold["conflict_type"],
                "predicted_type": result["conflict_type"],
                "type_match": "yes" if match else "no",
                "claim_match": "",
                "explanation_score": "",
                "notes": "",
                "status": "needs_manual_evaluation",
            }
        )
    if any(values[0] != values[1] for values in requests.values()):
        raise ValueError("Paper texts differ across prompting strategies.")
    return {"verified_records": len(records), "type_exact_matches": exact, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Assignment repository directory."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="Run or prepare all six requests.")
    run_parser.add_argument(
        "--provider", choices=("gemini", "openai"), default="gemini"
    )
    run_parser.add_argument("--model", default="gemini-3.5-flash-lite")
    run_parser.add_argument(
        "--request-delay",
        type=float,
        default=None,
        help="Seconds between requests; Gemini defaults to eight.",
    )
    run_parser.add_argument("--temperature", type=float, default=None)
    run_parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
    )
    run_parser.add_argument("--max-output-tokens", type=int, default=2000)
    run_parser.add_argument("--timeout", type=int, default=120)
    run_parser.add_argument("--run-id")
    run_parser.add_argument("--dry-run", action="store_true")
    verify_parser = commands.add_parser(
        "verify", help="Check artifacts and count exact category matches."
    )
    verify_parser.add_argument("--run-dir", type=Path, required=True)
    verify_parser.add_argument(
        "--evaluation-csv",
        type=Path,
        help="Create a manual scoring sheet without overwriting existing files.",
    )
    evaluate_parser = commands.add_parser(
        "evaluate", help="Update category scores and preserve manual scores."
    )
    evaluate_parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.command == "run":
            run_dir, successful = run(args)
            print(f"Run directory: {run_dir}")
            return 0 if successful else 1
        if args.command == "evaluate":
            rows = evaluate(args.root.resolve(), args.run_dir.resolve())
            print(f"Updated {len(rows)} rows: {args.run_dir / 'evaluation.csv'}")
            return 0
        result = verify(args.root.resolve(), args.run_dir.resolve())
        if args.evaluation_csv:
            with args.evaluation_csv.open("x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
                writer.writeheader()
                writer.writerows(result["rows"])
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "rows"}, indent=2
            )
        )
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
