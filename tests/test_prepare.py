import csv
import json
import tempfile
import unittest
from pathlib import Path
from src.prepare import prepare, reservoir

FIXTURE = Path(__file__).with_name('fixture_reviews.jsonl')


class PrepareTests(unittest.TestCase):
    def test_cleaning_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'clean.csv'
            profile = prepare(FIXTURE, out, Path(tmp)/'profile.json')
            with out.open(encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(profile['counts']['duplicate_exact_source'], 1)
            self.assertEqual(profile['counts']['missing_review_body'], 1)
            self.assertEqual(profile['counts']['invalid_rating'], 1)
            self.assertNotIn('user_id', rows[0])
            self.assertEqual(len(rows[0]['review_id']), 24)

    def test_sampling_is_deterministic(self):
        a = reservoir(list(range(200)), 12, 42)
        b = reservoir(list(range(200)), 12, 42)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 12)


if __name__ == '__main__':
    unittest.main()
