#run the checks with the saved answers

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag
from retrieval import read, save


class TestExperiment(unittest.TestCase):
    def setUp(self):
        self.example = rag.ROOT / "results"
        self.path, self.case, _ = next(rag.cases(self.example))

    def test_exact_assignments_and_grounding(self):
        cases = list(rag.cases(self.example))
        self.assertEqual(len(cases), 6)
        comparisons = read(self.example / "comparison.json")
        for path, case, papers in cases:
            request = rag.make_request(case, papers)
            original = read(rag.BASELINE / (case["pair"] + "__structured.request.json"))
            self.assertTrue(
                request["messages"][0]["content"].startswith(original["messages"][0]["content"])
            )
            for field in ("model", "temperature", "max_tokens", "response_format"):
                self.assertEqual(request[field], original[field])
            self.assertEqual(request, read(path / "request.json"))
            self.assertNotIn("evidence_a", request["messages"][1]["content"])
            self.assertNotIn("evidence_b", request["messages"][1]["content"])
            answer = rag.original_answer(path)
            self.assertEqual(answer, read(path / "output.json"))
            count, gaps = rag.check_citations(case, answer)
            saved = next(
                c for c in comparisons if c["pair"] == case["pair"] and c["k"] == case["k"]
            )
            self.assertEqual(count, saved["citations"])
            self.assertEqual(gaps, saved["uncited_sentences"])

    def test_partial_coverage_preserves_both_sources_and_flags_the_gap(self):
        answer = {"explanation": "Claim [A007]. Comparison [B003]. Missing evidence."}
        count, gaps = rag.check_citations(self.case, answer)
        self.assertEqual(count, 2)
        self.assertEqual(gaps, ["Missing evidence."])
        with self.assertRaises(ValueError):
            rag.check_citations(self.case, {"explanation": "Claim [A007]. Missing."})

    def test_unknown_or_missing_citations(self):
        for explanation in (
            "Uncited statement. Another claim [B999].",
            "A claim [A999]. Another claim [B999].",
            "A claim [A007]. An uncited conclusion.",
        ):
            with self.assertRaises(ValueError):
                rag.check_citations(self.case, {"explanation": explanation})

    def test_two_citations_in_one_sentence(self):
        answer = {"explanation": "The results differ [A007] [B003]."}
        self.assertEqual(rag.check_citations(self.case, answer), (2, []))

    def test_resume_uses_only_missing_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            cases = list(rag.cases(self.example))
            for path, data, _ in cases:
                dest = run / path.relative_to(self.example)
                for name in ("request.json", "retrieval.json"):
                    save(dest / name, read(path / name))
                if path != self.path:
                    save(dest / "response.json", self.fixture(path))
            response = self.fixture(self.path)
            with (
                patch.dict("os.environ", {"GEMINI_API_KEY": "unused"}),
                patch.object(rag.baseline, "call_api", return_value=response) as call,
            ):
                rag.generate(run)
                call.assert_called_once()
            self.assertEqual(len(list(run.glob("k*/*/output.json"))), 6)

    def fixture(self, path):
        import json

        message = {"content": json.dumps(read(path / "output.json"))}
        return {"choices": [{"finish_reason": "stop", "message": message}]}


if __name__ == "__main__":
    unittest.main()
