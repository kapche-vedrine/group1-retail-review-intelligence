"""Offline regression tests for the audited false-abstention fallback."""
import unittest
from src.review_rag import (
    ReviewRAG, asks_about_no_reaction,
    explicit_absence_evidence, extractive_absence_answer,
)

QUESTION = 'Which customer reviews explicitly state that a beauty product did NOT cause skin irritation?'
BAD = 'a' * 24
GOOD1 = 'b' * 24
GOOD2 = 'c' * 24
GOOD3 = 'd' * 24
OTHER = 'e' * 24


def row(rid, text):
    return {'review': {'review_id': rid, 'review_text': text,
                       'parent_asin': 'B123', 'rating': 5}}


ROWS = [
    row(BAD, 'Skin Irritation. This lotion caused severe irritation and broken skin.'),
    row(GOOD1, "This mask is great and it doesn't irritate my skin. I'd buy it again."),
    row(GOOD2, 'Used twice a day. Had no irritation from either product.'),
    row(OTHER, 'I have sensitive skin and use a soft brush.'),
    row(GOOD3, 'No skin irritation and pleasant scent.'),
]


class FakeRetriever:
    def search(self, question, top_k=5, pool_k=30):
        return {'hybrid': ROWS, 'timings_ms': {'fusion': 0.1}}


class GuardrailTests(unittest.TestCase):
    def test_detect_negative_intent(self):
        self.assertTrue(asks_about_no_reaction(QUESTION))
        self.assertFalse(asks_about_no_reaction('Which products caused skin irritation?'))
        self.assertFalse(asks_about_no_reaction('What is revenue in Luxembourg?'))

    def test_selects_exact_evidence_but_not_positives_or_bad_report(self):
        evidence = [r['review'] for r in ROWS]
        results = explicit_absence_evidence(QUESTION, evidence)
        self.assertEqual([r['review_id'] for r in results], [GOOD1, GOOD2, GOOD3])
        self.assertIn("doesn't irritate", results[0]['quote'])

    def test_no_fallback_for_other_questions(self):
        evidence = [r['review'] for r in ROWS]
        self.assertEqual(explicit_absence_evidence('What was total sales revenue?', evidence), [])

    def test_abstention_falls_back_to_retrieved_citations(self):
        def generator(messages, model):
            return 'The retrieved reviews do not provide sufficient evidence to answer this question.'
        result = ReviewRAG(FakeRetriever(), generator=generator).answer(QUESTION)
        self.assertEqual(result['answer_method'], 'extractive_negation_fallback')
        self.assertTrue(result['raw_llm_abstained'])
        self.assertEqual(result['citations']['cited_ids'], [GOOD1, GOOD2, GOOD3])
        self.assertFalse(result['citations']['unknown_cited_ids'])
        self.assertNotIn(BAD, result['answer'])

    def test_valid_llm_response_is_not_overwritten(self):
        def generator(messages, model):
            return f'A review reports no irritation [{GOOD1}].'
        result = ReviewRAG(FakeRetriever(), generator=generator).answer(QUESTION)
        self.assertEqual(result['answer_method'], 'llm')
        self.assertFalse(result['raw_llm_abstained'])
        self.assertEqual(result['citations']['cited_ids'], [GOOD1])

    def test_no_matching_evidence_keeps_abstention(self):
        class OnlyBad:
            def search(self, question, top_k=5, pool_k=30):
                return {'hybrid': [ROWS[0]], 'timings_ms': {}}
        def generator(messages, model):
            return 'The retrieved reviews do not provide sufficient evidence to answer this question.'
        result = ReviewRAG(OnlyBad(), generator=generator).answer(QUESTION)
        self.assertEqual(result['answer_method'], 'llm')
        self.assertFalse(result['citations']['has_citations'])

if __name__ == '__main__':
    unittest.main()
