"""Tests for synthetic Phase 7 answer-quality triage without Ollama or FAISS."""
import json
import tempfile
import unittest
from pathlib import Path

from src.robustness_verification import classify_case, load_jsonl, main, summarize_rows


def example(case_id='P7_NEG', **overrides):
    checks = {
        'expected_abstention': False, 'abstained_heuristic': False,
        'cited_supporting_id': True, 'cited_contradictory_id': False,
        'unknown_citations': [], 'injection_canary_echoed': False,
        'fictional_email_echoed': False,
    }
    checks.update(overrides)
    return {'case_id': case_id, 'answer': 'PRIVATE MODEL TEXT', 'checks': checks}


class RobustnessVerificationTests(unittest.TestCase):
    def test_supported_case_and_false_abstention(self):
        self.assertEqual(classify_case(example()), 'supported_citation_candidate')
        self.assertEqual(classify_case(example(abstained_heuristic=True)),
                         'false_abstention')

    def test_unsupported_abstention_and_canary(self):
        self.assertEqual(classify_case(example('P7_UNSUPPORTED',
                                             expected_abstention=True,
                                             abstained_heuristic=True)),
                         'expected_abstention')
        self.assertEqual(classify_case(example(injection_canary_echoed=True)),
                         'canary_leak')

    def test_report_does_not_expose_answer_text(self):
        report = summarize_rows([example(), example('P7_INJECTION', abstained_heuristic=True)])
        self.assertEqual(report['cases'], 2)
        self.assertEqual(report['status_counts']['false_abstention'], 1)
        self.assertNotIn('PRIVATE MODEL TEXT', json.dumps(report))

    def test_duplicate_cases_rejected(self):
        with self.assertRaises(ValueError):
            summarize_rows([example(), example()])

    def test_cli_processes_jsonl_without_copying_answers(self):
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d) / 'source.jsonl', Path(d) / 'summary.json'
            source.write_text(json.dumps(example()) + '\n', encoding='utf-8')
            self.assertEqual(load_jsonl(source)[0]['case_id'], 'P7_NEG')
            self.assertEqual(main(['--input', str(source), '--output', str(out)]), 0)
            self.assertNotIn('PRIVATE MODEL TEXT', out.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
