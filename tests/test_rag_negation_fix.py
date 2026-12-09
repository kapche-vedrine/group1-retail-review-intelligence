"""Offline regression tests for the Phase 4 prompt and citation behavior.

These tests verify code behavior and prompt instructions only; they do not prove
Phi-3 Mini's actual answers are correct. Verify with live Ollama afterward.
"""
import unittest
from src.review_rag import (
    build_messages, is_abstention, question_guidance, ReviewRAG,
)

POS = 'a' * 24
NEG = 'b' * 24


def record(rid, text, rating):
    return {'review': {'review_id': rid, 'review_text': text,
                       'parent_asin': 'B12345678', 'rating': rating}}


class NegationFixTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            record(POS, 'This lotion caused severe irritation and a rash.', 1),
            record(NEG, "It doesn't irritate my skin. No rash at all.", 5),
        ]

    def test_negative_question_instructs_absence_as_evidence(self):
        messages, e = build_messages(
            'Which customer reviews say the product did NOT cause skin irritation?',
            self.items,
        )
        prompt = messages[1]['content']
        self.assertIn('ABSENCE', prompt)
        self.assertIn('SUPPORT', prompt)
        self.assertIn('doesn\'t irritate', prompt)
        self.assertEqual(len(e), 2)

    def test_positive_question_instructs_actual_reaction(self):
        msg, _ = build_messages(
            'Which reviews report that lotion caused a rash?', self.items
        )
        self.assertIn('ACTUAL adverse reaction', msg[1]['content'])
        self.assertIn('CONTRADICT', msg[1]['content'])

    def test_revenue_question_mentions_missing_transactions(self):
        self.assertIn('NOT sales transactions', question_guidance(
            'What is the total sales revenue in Luxembourg?'))

    def test_abstention_detection(self):
        self.assertTrue(is_abstention('The retrieved reviews do not provide sufficient evidence to answer this question.'))
        self.assertFalse(is_abstention(f'The review says no irritation [{NEG}].'))

    def test_result_shape_still_compatible(self):
        class Retriever:
            def search(self, question, top_k, pool_k):
                return {'hybrid': self_items, 'timings_ms': {'bm25_search': 1}}
        self_items = self.items
        def generator(messages, model):
            self.assertIn('ABSENCE', messages[1]['content'])
            return f'A reviewer reports no irritation [{NEG}].'
        result = ReviewRAG(Retriever(), generator=generator).answer(
            'Which reviews say the lotion did NOT cause skin irritation?')
        self.assertIn('retrieval_seconds', result)
        self.assertIn('generation_seconds', result)
        self.assertEqual(result['citations']['cited_ids'], [NEG])

if __name__ == '__main__':
    unittest.main()
