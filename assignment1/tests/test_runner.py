"""Offline checks for isolation, provenance, and malformed model responses."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "runner", ROOT / "src" / "run_experiment.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for folder in ("inputs", "gold", "prompts"):
            (self.root / folder).mkdir()
        for name in ("common.txt", "direct.txt", "structured.txt"):
            (self.root / "prompts" / name).write_bytes(
                (ROOT / "prompts" / name).read_bytes()
            )
        for number in range(1, 4):
            pair_id = f"test-pair{number}"
            runner.write_json(
                self.root / "inputs" / f"{pair_id}.json",
                {
                    "paper_a": {
                        "title": "Paper One",
                        "text": "The method improves accuracy.",
                    },
                    "paper_b": {
                        "title": "Paper Two",
                        "text": "We could not reproduce the improvement.",
                    },
                },
            )
            runner.write_json(
                self.root / "gold" / f"{pair_id}.json",
                {
                    "pair_id": pair_id,
                    "conflict_type": "replication_failure",
                    "explanation": "SECRET_GOLD_SENTINEL",
                },
            )
        self.args = argparse.Namespace(
            root=self.root,
            model="mock-model",
            temperature=0,
            reasoning_effort=None,
            max_output_tokens=1000,
            timeout=1,
            run_id="test-run",
            dry_run=False,
        )

    # use mock responses so the tests never call an api
    def response(self, request, key, timeout):
        self.assertNotIn("SECRET_GOLD_SENTINEL", json.dumps(request))
        self.assertNotIn("test-secret", json.dumps(request))
        output = {
            "conflicting_claim": "The method improves accuracy.",
            "conflict_type": "replication_failure",
            "explanation": "Paper A reports an improvement. Paper B cannot reproduce it.",
        }
        return {
            "id": "mock-response",
            "model": "mock-snapshot",
            "status": "completed",
            "usage": {"input_tokens": 10, "output_tokens": 10},
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(output)}],
                }
            ],
        }

    def test_six_runs_preserve_identical_inputs_and_exclude_gold(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret"}):
            run_dir, success = runner.run(self.args, self.response)
        self.assertTrue(success)
        result = runner.verify(self.root, run_dir)
        self.assertEqual(result["verified_records"], 6)
        self.assertEqual(result["type_exact_matches"], 6)
        with self.assertRaises(FileExistsError):
            runner.run(self.args, self.response)

    def test_invalid_model_json_fails_without_fabricating_outputs(self):
        def invalid(request, key, timeout):
            response = self.response(request, key, timeout)
            response["output"][0]["content"][0]["text"] = '{"wrong": "field"}'
            return response

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret"}):
            run_dir, success = runner.run(self.args, invalid)
        self.assertFalse(success)
        self.assertEqual(len(list(run_dir.glob("*.output.json"))), 0)
        self.assertEqual(len(list(run_dir.glob("*.response.json"))), 1)
        with self.assertRaises(ValueError):
            runner.verify(self.root, run_dir)

    def test_changed_input_breaks_provenance_verification(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret"}):
            run_dir, _ = runner.run(self.args, self.response)
        source = self.root / "inputs" / "test-pair1.json"
        source.write_text(source.read_text() + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            runner.verify(self.root, run_dir)

    def test_dry_run_calls_no_api(self):
        self.args.dry_run = True

        def forbidden(*args):
            self.fail("Dry runs must not call the API.")

        with patch.dict(os.environ, {}, clear=True):
            run_dir, success = runner.run(self.args, forbidden)
        self.assertTrue(success)
        self.assertEqual(len(list(run_dir.glob("*.request.json"))), 6)
        self.assertEqual(len(list(run_dir.glob("*.response.json"))), 0)
        rows = runner.evaluate(self.root, run_dir)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["status"] == "pending" for row in rows))

    def test_gemini_preserves_inputs_and_provenance(self):
        self.args.provider = "gemini"
        self.args.request_delay = 8
        self.args.model = "gemini-3.5-flash-lite"
        seen = []

        def gemini(request, key, timeout):
            self.assertEqual(key, "gemini-test-secret")
            self.assertNotIn("SECRET_GOLD_SENTINEL", json.dumps(request))
            self.assertNotIn("gemini-test-secret", json.dumps(request))
            self.assertEqual(
                request["response_format"]["json_schema"]["schema"], runner.SCHEMA
            )
            seen.append(request)
            value = {
                "conflicting_claim": "The method improves accuracy.",
                "conflict_type": "replication_failure",
                "explanation": "Paper A reports improvement. Paper B cannot reproduce it.",
            }
            return {
                "id": "gemini-mock",
                "model": "gemini-3.5-flash-lite",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(value)},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            }

        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "gemini-test-secret"}
        ), patch.object(runner.time, "sleep") as sleep:
            run_dir, success = runner.run(self.args, gemini)
        self.assertTrue(success)
        self.assertEqual(sleep.call_count, 5)
        self.assertEqual(len(seen), 6)
        for index in (0, 2, 4):
            self.assertEqual(seen[index]["messages"][1], seen[index + 1]["messages"][1])
        manifest = runner.load_json(run_dir / "manifest.json")
        self.assertEqual(manifest["provider"], "gemini")
        self.assertEqual(manifest["endpoint"], runner.ENDPOINTS["gemini"])
        self.assertEqual(runner.verify(self.root, run_dir)["verified_records"], 6)

    def test_refusals_and_incomplete_responses_fail(self):
        with self.assertRaises(ValueError):
            runner.extract_output({"status": "incomplete", "output": []})
        with self.assertRaises(ValueError):
            runner.extract_output(
                {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "refusal"}]}],
                }
            )

    def test_sentence_count_retains_outputs_and_logs_warnings(self):
        explanation = (
            "Paper A supports variance correction, e.g. RAdam. "
            "Paper B emphasizes update magnitudes. Both papers find warmup useful. "
            "Their causal explanations differ."
        )
        value = {
            "conflicting_claim": "Variance correction explains the improvement.",
            "conflict_type": "methodological_disagreement",
            "explanation": explanation,
        }
        self.assertEqual(runner.validate_output(value), [])

        def short_explanation(request, key, timeout):
            response = self.response(request, key, timeout)
            result = dict(
                value, explanation="The studies disagree about the mechanism."
            )
            response["output"][0]["content"][0]["text"] = json.dumps(result)
            return response

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret"}):
            run_dir, success = runner.run(self.args, short_explanation)
        self.assertTrue(success)
        self.assertEqual(len(list(run_dir.glob("*.output.json"))), 6)
        manifest = runner.load_json(run_dir / "manifest.json")
        self.assertTrue(
            all(record["format_warnings"] for record in manifest["records"])
        )
        self.assertEqual(runner.verify(self.root, run_dir)["verified_records"], 6)


if __name__ == "__main__":
    unittest.main()
