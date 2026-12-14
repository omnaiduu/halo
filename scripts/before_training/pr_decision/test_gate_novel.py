"""Check compositional labels and file-list boundaries."""

import unittest

from gate_novel import build_row


def example(summary, entries):
    return {
        "repo": "example/demo",
        "number": 7,
        "context": f"Changed files ({summary} in total):\n{entries}\n\nDiff (may be cut):\n  fake.py (+11 -6)",
    }


def answers(row):
    return {q["task"]: q["choices"][q["answer"]] for q in build_row(row)["questions"]}


class NovelTest(unittest.TestCase):
    def test_mixed_paths_deletion_only_in_test(self):
        row = example("2 files, +2 -2", "  lib/a.py (+2 -0)\n  lib/a.TEST.py (+0 -2)")
        self.assertEqual(
            answers(row),
            {
                "mixed_paths": "Yes",
                "outside_deletion": "No",
                "single_area_edit": "Yes",
                "review_union": "Yes",
                "net_lines": "Equal",
            },
        )
        self.assertEqual(build_row(row), build_row({**row, "questions": [{"answer": 0}]}))

    def test_different_areas_with_no_tests(self):
        row = example("2 files, +1 -4", "  src/contest.py (+1 -4)\n  README (+0 -0)")
        self.assertEqual(
            answers(row),
            {
                "mixed_paths": "No",
                "outside_deletion": "Yes",
                "single_area_edit": "No",
                "review_union": "Yes",
                "net_lines": "Fewer",
            },
        )

    def test_root_files_grouped(self):
        row = example("2 files, +6 -0", "  README (+3 -0)\n  LICENSE (+3 -0)")
        self.assertEqual(answers(row)["review_union"], "No")
        self.assertEqual(answers(row)["net_lines"], "More")

    def test_incomplete_or_inconsistent_listing(self):
        for summary in ("2 files, +3 -1", "1 files, +3 -0"):
            with self.assertRaises(ValueError):
                build_row(example(summary, "  main.py (+3 -1)"))
