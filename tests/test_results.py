"""Public aggregate checks run with the standard library alone."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.check_results import COMPARISONS, DATA, RANDOM, TARGET, compare, load, macro_f1, recall


class ResultTests(unittest.TestCase):
    def test_macro_f1_gives_equal_weight_to_classes(self):
        matrix = (7, 0, 0, 0, 1, 1, 0, 0, 1)
        self.assertAlmostEqual(macro_f1(matrix), (1 + 2 / 3 + 2 / 3) / 3)

    def test_paired_effects_and_recall(self):
        data = load()
        expected = {
            (48, "speed"): (2.96, 10),
            (48, "turn"): (6.14, 11),
            (96, "speed"): (4.65, 11),
            (96, "turn"): (2.99, 11),
        }
        for (budget, head), (delta, wins) in expected.items():
            a, b, count = compare(data, budget, head, RANDOM, TARGET)
            self.assertEqual((round(100 * (b - a), 2), count), (delta, wins))
        a, b, _ = compare(data, 96, "speed", *COMPARISONS[2][1:])
        self.assertEqual(round(100 * (b - a), 2), -3.79)
        self.assertEqual(
            [round(100 * recall(data, 96, c, 2), 2) for c in (RANDOM, TARGET)], [34.38, 48.81]
        )

    def test_incomplete_or_duplicate_pairs_fail(self):
        lines = DATA.read_text().splitlines()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "counts.csv"
            for rows in (lines[:-1], [*lines, lines[1]]):
                path.write_text("\n".join(rows))
                with self.assertRaises(ValueError):
                    load(path)
