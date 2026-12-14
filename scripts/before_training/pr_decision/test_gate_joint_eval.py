"""Offline checks of joint PR evaluation with two fixed position-dependent decisions."""

import json
import unittest
from types import SimpleNamespace

import torch
from gate_joint import decide
from gate_joint_eval import evaluate, metrics
from tokenizers import Tokenizer, models, pre_tokenizers


class PositionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(4, 2)
        self.calls = []

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, logits_to_keep, use_cache):
        self.calls.append(input_ids)
        assert len(logits_to_keep) == 2
        return SimpleNamespace(logits=torch.tensor([[[0, 3, 1, 0], [0, 1, 3, 0]]]).float().log())


class JointEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.model = PositionModel()
        self.tokenizer = Tokenizer(models.WordLevel({"UNK": 0, "A": 1, "B": 2, "?": 3}, unk_token="UNK"))
        self.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.row = {
            "repo": "demo",
            "number": 1,
            "context": "Edit",
            "questions": [
                {"question": "One?", "choices": ["Y", "N"], "answer": 0, "source": "git", "task": "a"},
                {"question": "Two?", "choices": ["Y", "N"], "answer": 1, "source": "teacher", "task": "b"},
            ],
        }

    def test_unlabelled_output(self):
        questions = [{"question": q["question"], "choices": q["choices"]} for q in self.row["questions"]]
        questions[1]["levels"] = [2, 0]
        first, second = decide(self.model, self.tokenizer, self.row["context"], questions)
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(first["choice"], "Y")
        self.assertAlmostEqual(first["probabilities"]["Y"], 0.75, places=6)
        self.assertAlmostEqual(second["expected_score"], 0.5, places=6)

    def test_order_and_labels(self):
        primary = evaluate(self.model, self.tokenizer, [json.dumps(self.row)])
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(primary["overall"]["accuracy"], 1)
        self.assertEqual(primary["recall"]["a"]["Y"], {"n": 1, "recall": 1})
        self.assertAlmostEqual(primary["overall"]["ece"], 0.25, places=6)
        self.row["questions"][0]["answer"] = 1
        report = evaluate(self.model, self.tokenizer, [json.dumps(self.row)], check_order=True)
        self.assertEqual(len(self.model.calls), 3)
        torch.testing.assert_close(self.model.calls[0], self.model.calls[1])
        self.assertEqual(report["per_task"]["a"]["accuracy"], 0)
        self.assertEqual(report["per_source"]["teacher"]["accuracy"], 1)
        self.assertEqual(report["reversed_question_flip_rate"], 1)
        self.assertEqual(report["overall"]["accuracy"], 0.5)
        self.assertAlmostEqual(metrics([(True, 0.8), (False, 1.0)])["ece"], 0.6)

    def test_contrasts_use_answer_text(self):
        left, right = self.row["questions"]
        left["task"], right["task"] = "test_any", "test_only"

        def report():
            return evaluate(self.model, self.tokenizer, [json.dumps(self.row)])["contrasts"]

        self.assertEqual(report()["test_any/test_only"]["both_correct"], 1)
        right["choices"].reverse()
        self.assertEqual(report(), {})
        right["answer"] = 0
        self.assertEqual(report()["test_any/test_only"]["both_correct"], 0)

    def test_invalid_data_fails(self):
        line = json.dumps(self.row)
        self.row["questions"][0]["answer"] = True
        for lines in ([], [""], ["{}"], [line, line], [json.dumps(self.row)]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                evaluate(self.model, self.tokenizer, lines)
        with self.assertRaisesRegex(ValueError, "tokens exceed"):
            evaluate(self.model, self.tokenizer, [line], limit=1)


if __name__ == "__main__":
    unittest.main()
