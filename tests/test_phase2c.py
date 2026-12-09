import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.hybrid_search import reciprocal_rank_fusion
from src.annotation_pipeline import (
    cohen_kappa, retrieval_metrics, write_csv, read_csv,
    merge_labels, evaluate, ANNOTATION_COLUMNS, prepare,
)


def row(rid):
    return {'review_id': rid, 'review_text': 'review ' + rid,
            'parent_asin': 'B001', 'rating': '2.0'}


class FusionTests(unittest.TestCase):
    def test_rrf_combines_rankings_with_shared_ids(self):
        fused = reciprocal_rank_fusion({
            'bm25': [(row('A'), 100), (row('B'), 20)],
            'faiss_flat': [(row('B'), 0.9), (row('C'), 0.8)],
        }, rrf_k=60, top_k=3)
        self.assertEqual(fused[0]['review']['review_id'], 'B')
        self.assertEqual(fused[0]['ranks'], {'bm25': 2, 'faiss_flat': 1})
        self.assertEqual({x['review']['review_id'] for x in fused}, {'A', 'B', 'C'})

    def test_rrf_dedupes_within_one_ranked_method(self):
        fused = reciprocal_rank_fusion({'bm25': [(row('X'), 3), (row('X'), 2)]})
        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0]['score'], 1 / 61)

    def test_rrf_empty_and_invalid(self):
        self.assertEqual(reciprocal_rank_fusion({'bm25': [], 'faiss': []}), [])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({'x': []}, rrf_k=0)


class AnnotationTests(unittest.TestCase):
    def test_negation_labels_not_inferred_from_rating(self):
        scores = retrieval_metrics(['A', 'B'], {'A': 0, 'B': 2, 'C': 1}, k=2)
        self.assertAlmostEqual(scores['precision_at_k'], 0.5)
        self.assertAlmostEqual(scores['mrr_at_k'], 0.5)
        self.assertAlmostEqual(scores['pooled_recall_at_k'], 1.0)
        self.assertGreater(scores['ndcg_at_k'], 0)
        self.assertLess(scores['ndcg_at_k'], 1)

    def test_pooled_recall_undefined_if_no_positives(self):
        scores = retrieval_metrics(['A'], {'A': 1}, k=1)
        self.assertIsNone(scores['pooled_recall_at_k'])
        self.assertFalse(scores['pool_has_relevant'])

    def test_missing_human_label_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'Missing human judgments'):
            retrieval_metrics(['unknown'], {}, 10)

    def test_agreement(self):
        self.assertAlmostEqual(cohen_kappa([0, 1, 2], [0, 1, 2]), 1.0)
        self.assertIsNone(cohen_kappa([0, 0], [0, 0]))

    def test_merge_and_score_requires_adjudication(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            base = [
                {'query_id':'Q1', 'category':'negation', 'query':'no rash?',
                 'review_id':'A', 'parent_asin':'B001', 'rating':'5',
                 'review_text':'no rash', 'relevance_0_1_2':'2', 'reason_optional':''},
                {'query_id':'Q1', 'category':'negation', 'query':'no rash?',
                 'review_id':'B', 'parent_asin':'B002', 'rating':'1',
                 'review_text':'bad box', 'relevance_0_1_2':'0', 'reason_optional':''},
            ]
            write_csv(out/'annotator_A.csv', base, ANNOTATION_COLUMNS)
            other = [dict(x) for x in base]
            other[1]['relevance_0_1_2'] = '1'
            write_csv(out/'annotator_B.csv', other, ANNOTATION_COLUMNS)
            summary = merge_labels(out/'annotator_A.csv', out/'annotator_B.csv', out)
            self.assertEqual(summary['disagreements'], 1)
            self.assertEqual(read_csv(out/'final_labels.csv')[1]['relevance_0_1_2'], '')
            rankings = [
                {'query_id':'Q1', 'method':'bm25', 'rank':1,'review_id':'A','model_score':3},
                {'query_id':'Q1', 'method':'bm25', 'rank':2,'review_id':'B','model_score':1},
            ]
            write_csv(out/'rankings_private.csv', rankings,
                      ['query_id', 'method', 'rank', 'review_id', 'model_score'])
            with self.assertRaisesRegex(ValueError, 'grade'):
                evaluate(out/'final_labels.csv', out/'rankings_private.csv', out, k=2)
            judged = read_csv(out/'final_labels.csv')
            judged[1]['relevance_0_1_2'] = '0'
            write_csv(out/'final_labels.csv', judged, list(judged[0]))
            scores = evaluate(out/'final_labels.csv', out/'rankings_private.csv', out, k=2)
            self.assertAlmostEqual(scores['bm25']['precision_at_k'], 0.5)

    @patch('src.annotation_pipeline.HybridRetriever')
    def test_prepare_blinds_model_and_dedupes(self, mock_hybrid):
        fake = mock_hybrid.return_value
        fake.search.return_value = {
            'bm25': [(row('A'), 3), (row('B'), 2)],
            'faiss': [(row('B'), 0.8), (row('C'), 0.7)],
            'hybrid': [
                {'review': row('B'), 'score': .03},
                {'review': row('A'), 'score': .02},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            q = out/'questions.json'
            q.write_text(json.dumps([{'query_id':'Q1', 'category':'x',
                                      'query':'test search'}]), encoding='utf-8')
            annotations, rankings = prepare(out, out/'fake.csv', q, out/'out',
                                            top_k=2, pool_k=2, limit_queries=1)
            self.assertEqual(len(annotations), 3)
            self.assertEqual(len(rankings), 6)
            self.assertTrue(all('method' not in x for x in annotations))
            self.assertEqual(len({x['review_id'] for x in annotations}), 3)


if __name__ == '__main__':
    unittest.main()
