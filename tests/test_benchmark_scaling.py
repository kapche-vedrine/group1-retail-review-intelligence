"""Fast, offline unit tests; do not download FAISS or transformer models."""
import json
import tempfile
import unittest
from pathlib import Path

from src.benchmark_scaling import load_queries, choose_sizes, summary_ms, overlap_fraction


class BenchmarkScalingTests(unittest.TestCase):
    def test_sizes_sorted_and_deduplicated(self):
        self.assertEqual(choose_sizes([10, 3, 10], 10), [3, 10])

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            choose_sizes([101], 100)
        with self.assertRaises(ValueError):
            choose_sizes([0, 1], 100)

    def test_summary(self):
        self.assertEqual(summary_ms([1, 2, 3, 4, 5]), (3, 5))

    def test_overlap(self):
        self.assertEqual(overlap_fraction(['x', 'y'], ['x', 'z']), 0.5)
        self.assertEqual(overlap_fraction([], []), 0.0)

    def test_query_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'questions.json'
            path.write_text(json.dumps([
                {'query_id': 'Q01', 'query': 'rash'},
                {'query_id': 'Q02', 'query': 'no rash'},
            ]))
            self.assertEqual(len(load_queries(path)), 2)
            path.write_text(json.dumps([{'query_id': 'Q01', 'query': ''}]))
            with self.assertRaises(ValueError):
                load_queries(path)


if __name__ == '__main__':
    unittest.main()
