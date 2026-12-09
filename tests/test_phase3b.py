import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.annotate_solo import COLS, read_rows, validate_resume, safe_save, progress
from src.prepare_holdout import holdout_preflight
from src.reranker_common import labeled_data, target_from_grade, metrics_at_k, read_rankings
from src.train_reranker import data_splits
from src.evaluate_reranker import verify_test_split, compile_comparison


def label(qid, rid='R1', grade='0'):
    return {'query_id':qid,'category':'test','query':'What is the issue?',
            'review_id':rid,'parent_asin':'B001','rating':'5',
            'review_text':'The item caused irritation.','relevance_0_1_2':grade,
            'reason_optional':''}


class Phase3BTests(unittest.TestCase):
    def test_grade_target_preserves_partial(self):
        self.assertEqual([target_from_grade(x) for x in ('0','1','2')],[0.0,0.5,1.0])

    def test_train_val_split_explicit(self):
        rows=[label(f'Q0{i}', grade=('2' if i%2 else '0')) for i in range(1,7)]
        training,val=data_splits(rows)
        self.assertEqual(len(training),5)
        self.assertEqual([r['query_id'] for r in val],['Q06'])
        with self.assertRaisesRegex(ValueError, 'ONLY Q01'):
            data_splits(rows+[label('Q07')])

    def test_test_split_rejects_leakage(self):
        metadata={'train_query_ids':['Q01','Q02','Q03','Q04','Q05'],
                  'validation_query_ids':['Q06'],
                  'held_out_test_query_ids':['Q07','Q08','Q09','Q10','Q11','Q12']}
        verify_test_split([label(f'Q{i:02}') for i in range(7,13)],metadata)
        with self.assertRaisesRegex(ValueError, 'Test set'):
            verify_test_split([label('Q01')],metadata)

    def test_new_annotation_pool_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            queries=root/'queries.json'
            queries.write_text('[]')
            output=root/'holdout'
            holdout_preflight(output,queries)
            output.mkdir()
            (output/'annotator_A.csv').write_text('precious labels')
            with self.assertRaises(FileExistsError):
                holdout_preflight(output,queries)

    def test_resume_and_validate(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'test.csv'
            rows=[label('Q07','A',''),label('Q07','B','2')]
            safe_save(path,rows)
            reread=read_rows(path)
            validate_resume(rows,reread)
            self.assertEqual(progress(reread),(1,2))
            wrong=[dict(x) for x in reread]
            wrong[0]['review_text']='modified review'
            with self.assertRaisesRegex(ValueError,'Input changed'):
                validate_resume(rows,wrong)

    def test_metric_relevance_and_recall(self):
        m=metrics_at_k(['A','B'],{'A':2,'B':0,'C':2},k=2)
        self.assertEqual(m['precision_at_k'],0.5)
        self.assertEqual(m['pooled_recall_at_k'],0.5)
        self.assertEqual(m['mrr_at_k'],1.0)
        self.assertTrue(0<m['ndcg_at_k']<1)

    def test_rerank_same_pool(self):
        rows=[label('Q07','A','2'),label('Q07','B','0'),label('Q07','C','1')]
        ranked={'Q07':{'bm25':['B','A'],'faiss_flat':['B','C'], 'hybrid_rrf':['A','B']}}
        scores_a={('Q07','A'):0.1,('Q07','B'):0.7,('Q07','C'):0.3}
        scores_b={('Q07','A'):0.8,('Q07','B'):0.1,('Q07','C'):0.4}
        metrics=compile_comparison(rows,ranked,scores_a,scores_b,k=2)
        d={r['method']:r for r in metrics}
        self.assertGreater(d['finetuned_crossencoder']['ndcg_at_k'],d['pretrained_crossencoder']['ndcg_at_k'])
        self.assertEqual(d['finetuned_crossencoder']['precision_at_k'],1/2)
        self.assertEqual(d['pretrained_crossencoder']['precision_at_k'],0/2)

    def test_unlabeled_reject(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'file.csv'
            safe_save(path,[label('Q07','A','')])
            with self.assertRaisesRegex(ValueError,'Every pair'):
                labeled_data(path)


if __name__=='__main__':
    unittest.main()
