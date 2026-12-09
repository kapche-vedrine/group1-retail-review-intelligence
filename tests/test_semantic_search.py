"""Cheap tests for integrity and reproducibility. No model download needed."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.semantic_search import read_reviews, sha256_file


class SemanticIndexMetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'reviews.csv'

    def tearDown(self):
        self.tmp.cleanup()

    def write_rows(self, rows):
        with self.path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['review_id', 'parent_asin', 'rating', 'review_text'])
            writer.writeheader()
            writer.writerows(rows)

    def test_reads_csv_and_preserves_order(self):
        self.write_rows([
            {'review_id': 'a', 'parent_asin': 'p1', 'rating': '1', 'review_text': 'a painful rash'},
            {'review_id': 'b', 'parent_asin': 'p2', 'rating': '5', 'review_text': 'nice scent'},
        ])
        rows = read_reviews(self.path)
        self.assertEqual([r['review_id'] for r in rows], ['a', 'b'])

    def test_duplicate_ids_rejected(self):
        self.write_rows([
            {'review_id': 'a', 'parent_asin': 'p1', 'rating': '1', 'review_text': 'rash'},
            {'review_id': 'a', 'parent_asin': 'p2', 'rating': '2', 'review_text': 'itch'},
        ])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            read_reviews(self.path)

    def test_blank_reviews_excluded(self):
        self.write_rows([
            {'review_id': 'a', 'parent_asin': 'p1', 'rating': '1', 'review_text': ''},
            {'review_id': 'b', 'parent_asin': 'p2', 'rating': '5', 'review_text': 'soft skin'},
        ])
        self.assertEqual(len(read_reviews(self.path)), 1)

    def test_checksum_changes_if_file_changes(self):
        self.path.write_text('first', encoding='utf-8')
        first = sha256_file(self.path)
        self.path.write_text('second', encoding='utf-8')
        self.assertNotEqual(first, sha256_file(self.path))


if __name__ == '__main__':
    unittest.main()
