"""Offline Phase 6A tests: neither machine learning libraries nor raw data needed."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.phase6_data_scale import full_ingestion, reservoir_sample_csv, sample_for_scaling
from src.prepare import FIELDS


FIXTURE = Path(__file__).with_name('fixture_reviews.jsonl')


class Phase6Tests(unittest.TestCase):
    def test_full_ingestion_preserves_preprocessing_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'all.csv'
            manifest = full_ingestion(FIXTURE, out, root / 'profile.json', root / 'manifest.json')
            self.assertEqual(manifest['counts']['cleaned_reviews'], 2)
            with out.open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertNotIn('user_id', rows[0])
            self.assertEqual(manifest['cleaned_csv_sha256'], __import__('hashlib').sha256(out.read_bytes()).hexdigest())
            self.assertEqual(json.loads((root/'profile.json').read_text())['output_file'], str(out))

    def test_no_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'full.csv'
            full_ingestion(FIXTURE, output, root/'profile.json', root/'manifest.json')
            with self.assertRaises(FileExistsError):
                full_ingestion(FIXTURE, output, root/'profile.json', root/'manifest.json')

    def _create_full_csv(self, root, n=60):
        path = root / 'all.csv'
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for i in range(n):
                writer.writerow(dict(review_id=f'id{i:04}', parent_asin='P0', rating=5,
                                     title='Title', text='Body', review_text=f'review {i}',
                                     timestamp_ms=i, verified_purchase=True,
                                     helpful_vote=0))
        return path

    def test_deterministic_sample_without_duplicate_review_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._create_full_csv(root)
            self.assertEqual(reservoir_sample_csv(source, root/'sample1.csv', 20, 42), 60)
            reservoir_sample_csv(source, root/'sample2.csv', 20, 42)
            self.assertEqual((root/'sample1.csv').read_bytes(), (root/'sample2.csv').read_bytes())
            with (root/'sample1.csv').open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(set(row['review_id'] for row in rows)), 20)
            self.assertNotEqual([r['review_id'] for r in rows], sorted([r['review_id'] for r in rows]))

    def test_sample_larger_than_population_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._create_full_csv(root, n=3)
            target = root/'no.csv'
            with self.assertRaisesRegex(ValueError, 'Only 3 rows'):
                reservoir_sample_csv(source, target, 4)
            self.assertFalse(target.exists())
            with self.assertRaises(ValueError):
                reservoir_sample_csv(source, target, 0)

    def test_sample_manifest_has_metadata_and_no_source_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._create_full_csv(root)
            sample = root/'subset.csv'
            manifest = sample_for_scaling(source, 15, sample, root/'manifest.json', seed=7)
            self.assertEqual(manifest['total_cleaned_reviews'], 60)
            self.assertEqual(manifest['sample_size'], 15)
            self.assertEqual(manifest['shuffle_seed'], 8)
            self.assertTrue(sample.exists())
            with self.assertRaises(ValueError):
                reservoir_sample_csv(source, source, 5)


if __name__ == '__main__':
    unittest.main()
