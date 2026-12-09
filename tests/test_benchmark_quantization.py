"""Offline unit tests: no model download or Ollama server required."""
import json
import tempfile
import unittest
from pathlib import Path
from src.benchmark_quantization import (load_questions, ns_to_ms,
                                         is_abstention, citation_analysis,
                                         summarise)


class QuantizationBenchmarkTests(unittest.TestCase):
    def test_duration_conversion(self):
        self.assertEqual(ns_to_ms(123456789), 123.457)
        self.assertIsNone(ns_to_ms(None))

    def test_abstention_detector(self):
        self.assertTrue(is_abstention('The retrieved reviews do not provide sufficient evidence.'))
        self.assertFalse(is_abstention('No irritation [1234567890abcdef12345678]'))

    def test_citations_checked_against_sources(self):
        r = citation_analysis('[1234567890abcdef12345678] [ffffffffffffffffffffffff]', ['1234567890abcdef12345678'])
        self.assertTrue(r['has_citations'])
        self.assertEqual(r['unknown_citations'], ['ffffffffffffffffffffffff'])

    def test_duplicate_question_ids_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td)/'q.json'
            f.write_text(json.dumps([{'query_id':'Q1','query':'hello'}, {'query_id':'Q1','query':'there'}]))
            with self.assertRaises(ValueError):
                load_questions(f)

    def test_model_summary(self):
        rows = [
          {'model':'a','wall_ms':10,'model_load_ms':1,'generation_ms':8,'generation_tokens_per_second':10,'abstained':False,'has_citations':True,'unknown_citations':[]},
          {'model':'a','wall_ms':20,'model_load_ms':0,'generation_ms':18,'generation_tokens_per_second':20,'abstained':True,'has_citations':False,'unknown_citations':[]},
        ]
        s = summarise(rows)[0]
        self.assertEqual(s['median_wall_ms'], 15)
        self.assertEqual(s['abstention_rate'], .5)
        self.assertEqual(s['uncited_answer_rate'], .5)


if __name__ == '__main__':
    unittest.main()
