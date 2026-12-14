"""Offline checks of paired rule labels and the sparse SFT row format."""

import random
import unittest
from pathlib import Path

from gate_joint_data import questions
from gate_joint_train import encode_row, recipe
from tokenizers import Tokenizer, models, pre_tokenizers


class DataTest(unittest.TestCase):
    def test_paired_rules(self):
        label = {
            "behavior_change": "refactor_only",
            "component": "api",
            "review_effort": "high",
            "public_api_change": "no",
        }
        paths = [("test/a.py", 0, 2), ("app/b.py", 1, 0)]
        wording = set()
        for split in ("train", "eval"):
            qs = questions({**label, "split": split}, {"api": "API", "web": "Frontend"}, paths, random.Random(2))
            self.assertEqual(len(qs), 10)
            self.assertTrue(wording.isdisjoint(q["question"] for q in qs))
            wording.update(q["question"] for q in qs)
            answers = {q["task"]: q["choices"][q["answer"]] for q in qs}
            for left, right in (("test_any", "test_only"), ("remove_any", "remove_all"), ("cross_area", "many_areas")):
                self.assertEqual((answers[left], answers[right]), ("Yes", "No"))
            self.assertEqual(answers["component"], "API")
            self.assertEqual(answers["caller_impact"], "No")

    def test_only_labels_change(self):
        t = Tokenizer(models.WordLevel({"UNK": 0, "A": 1, "B": 2, "?": 3}, unk_token="UNK"))
        t.pre_tokenizer = pre_tokenizers.Whitespace()
        q = {"question": "Any edits?", "choices": ["Yes", "No"], "answer": 0}
        example = {"context": "diff", "questions": [q] * 10}
        a = encode_row(t, example, 1024)
        q["answer"] = 1
        b = encode_row(t, example, 1024)
        self.assertEqual(a["input_ids"], b["input_ids"])
        self.assertEqual(a["labels"].count(1), 10)
        self.assertEqual(b["labels"].count(2), 10)
        self.assertEqual({x for x, y in zip(a["input_ids"], a["labels"], strict=True) if y != -100}, {3})
        q["answer"] = -1
        with self.assertRaises(ValueError):
            encode_row(t, example, 1024)

    def test_resume_recipe(self):
        config = recipe(Path("/data"))
        self.assertEqual(config["dataset"], "/data/dataset")
        self.assertFalse(config["save_only_model"])
        self.assertFalse(config["packing"])
        self.assertFalse(config["train_on_completions_only"])
        self.assertEqual(config["moe_balancing"], "none")


class PolicyVariationTest(unittest.TestCase):
    def test_pair_inversion_preserves_disagreements(self):
        from gate_balanced import INVERSE, PAIRS, vary  # noqa: PLC0415

        row = {
            "questions": [
                {"task": task, "question": task, "choices": ["No", "Yes"], "answer": i}
                for pair in PAIRS
                for i, task in enumerate(pair)
            ]
        }
        vary(row, random.Random(0))
        self.assertTrue(any(q["question"] in INVERSE.values() for q in row["questions"]))
        for a, b in zip(row["questions"][::2], row["questions"][1::2], strict=True):
            self.assertNotEqual(a["answer"], b["answer"])
            self.assertEqual(a["answer"], int(a["question"] in INVERSE.values()))


if __name__ == "__main__":
    unittest.main()
