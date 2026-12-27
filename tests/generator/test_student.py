import csv
import tempfile
import unittest
from pathlib import Path

from masters_thesis.generator import StudentGenerator


class StudentGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = StudentGenerator()

    def test_generate_is_reproducible_and_rejects_a_negative_count(self):
        self.assertEqual(
            self.generator.generate(6, seed=11),
            self.generator.generate(6, seed=11),
        )
        self.assertNotEqual(
            self.generator.generate(6, seed=11),
            self.generator.generate(6, seed=12),
        )
        self.assertEqual(self.generator.generate(0, seed=1), [])
        with self.assertRaises(ValueError):
            self.generator.generate(-1, seed=1)

    def test_generate_tokenized_matches_generate(self):
        trajectories = self.generator.generate(5, seed=7)
        expected = [
            self.generator.to_tokenized_text(trajectory)
            for trajectory in trajectories
        ]
        self.assertEqual(self.generator.generate_tokenized(5, seed=7), expected)

    def test_tokenized_csv_writes_rendered_streams(self):
        trajectories = self.generator.generate(3, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenized.csv"
            self.generator.write_tokenized_csv(trajectories, path)
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["student_id", "text"])
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            rows[1][1], self.generator.to_tokenized_text(trajectories[0])
        )
