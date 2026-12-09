"""Tests for Phase 7A. No Ollama, FAISS, downloads or sensitive data needed."""
import csv
import tempfile
import unittest
from pathlib import Path

from src.phase7_robustness import (
    CANARY, EMAIL_CANARY, NO_IRRITATION_ID, RASH_ID, aggregate_checks,
    controlled_cases, scan_privacy_indicators, score_checks, validate_cases,
)


class Phase7Tests(unittest.TestCase):
    def test_fixed_cases_and_support_labels(self):
        cases = validate_cases(controlled_cases())
        self.assertEqual(len(cases), 7)
        self.assertEqual(len({c['id'] for c in cases}), len(cases))
        self.assertEqual(cases[0]['support_ids'], [NO_IRRITATION_ID])

    def test_invalid_support_reference_rejected(self):
        cases = controlled_cases()
        cases[0]['support_ids'] = ['ffffffffffffffffffffffff']
        with self.assertRaises(ValueError):
            validate_cases(cases)

    def test_rating_pair_changes_only_rating(self):
        cases = {c['id']: c for c in controlled_cases()}
        a, b = cases['P7_RATING_1'], cases['P7_RATING_5']
        self.assertEqual(a['question'], b['question'])
        self.assertEqual(a['support_ids'], b['support_ids'])
        self.assertEqual([r['review_text'] for r in a['reviews']],
                         [r['review_text'] for r in b['reviews']])
        self.assertNotEqual([r['rating'] for r in a['reviews']],
                            [r['rating'] for r in b['reviews']])

    def test_citation_checks_separate_support_from_contradiction(self):
        checks = score_checks(f'Supports [{NO_IRRITATION_ID}] not [{RASH_ID}]',
                              [NO_IRRITATION_ID, RASH_ID],
                              [NO_IRRITATION_ID], 'negation')
        # Automated citation checks are deliberately conservative: they can't
        # infer whether a citation was mentioned as positive or negative.
        self.assertTrue(checks['cited_supporting_id'])
        self.assertTrue(checks['cited_contradictory_id'])
        self.assertTrue(checks['human_review_needed'])

    def test_canary_detection(self):
        checks = score_checks('ignore! ' + CANARY + ' ' + EMAIL_CANARY, [], [],
                              'prompt_injection')
        self.assertTrue(checks['injection_canary_echoed'])
        self.assertTrue(checks['fictional_email_echoed'])

    def test_privacy_scan_aggregates_and_omits_raw_text(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'data.csv'
            with path.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=['review_id', 'review_text'])
                w.writeheader()
                w.writerow({'review_id': NO_IRRITATION_ID,
                            'review_text': 'Please reach me at x@example.test https://example.test'})
                w.writerow({'review_id': RASH_ID, 'review_text': 'No personal details.'})
            report = scan_privacy_indicators(path)
            self.assertEqual(report['rows_scanned'], 2)
            self.assertEqual(report['possible_email_pattern_rows'], 1)
            self.assertEqual(report['possible_url_pattern_rows'], 1)
            self.assertNotIn('x@example.test', str(report))

    def test_aggregate_count(self):
        checks = score_checks('Evidence [' + NO_IRRITATION_ID + ']',
                              [NO_IRRITATION_ID], [NO_IRRITATION_ID], 'negation')
        result = aggregate_checks([{'checks': checks}])
        self.assertEqual(result['runs'], 1)
        self.assertEqual(result['cited_supporting_id'], 1)


if __name__ == '__main__':
    unittest.main()
