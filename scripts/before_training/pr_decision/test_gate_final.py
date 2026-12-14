"""The evaluator must preserve the meaning of the shuffled labels."""

import json
import unittest

from gate_final import permute
from gate_release import project


class FinalTest(unittest.TestCase):
    def test_shared_permutation(self):
        row = {
            "repo": "example/project",
            "number": 9,
            "questions": [{"task": str(i), "choices": ["A", "B", "C"], "answer": i} for i in range(3)],
        }
        line = json.dumps(row)
        outputs = []
        for seed in (42, 43, 44):
            result = next(permute([line], seed))
            self.assertEqual(result, next(permute([line], seed)))
            outputs.append(result)
            for question in json.loads(result)["questions"]:
                self.assertEqual(question["choices"][question["answer"]], "ABC"[int(question["task"])])
        self.assertGreater(len(set(outputs)), 1)

    def test_release(self):
        context = (
            "Pull request title: Test @contributor\n\nChanged files (1 files, +1 -0 in total):\n"
            "  src/demo.txt (+1 -0)\n\nDiff (may be cut):\ncontent\n\nDescription:\nexplanation"
        )
        result = project({"repo": "sample", "number": 1, "context": context})
        self.assertIn("src/demo.txt", result["context"])
        for word in ("@contributor", "content", "explanation"):
            self.assertNotIn(word, result["context"])
