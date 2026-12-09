"""Held-out Q07-Q12 reranker assessment; never loads test labels for training.

Uses the SAME judged candidate union for the pretrained and fine-tuned
cross-encoders. BM25/FAISS/hybrid top-10 are also shown as retrieval baselines.
Outputs: results/reranker_pilot/metrics_by_query.csv, metrics_summary.json

Run:
  python -m src.evaluate_reranker
"""

import argparse
import csv
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from src.reranker_common import (configure_cpu, labeled_data, read_rankings,
                                 metrics_at_k, sha256_file)
from src.train_reranker import MODEL_NAME


def verify_test_split(rows, metadata):
    seen={r['query_id'] for r in rows}
    training=set(metadata['train_query_ids'])|set(metadata['validation_query_ids'])
    expected=set(metadata['held_out_test_query_ids'])
    if seen != expected:
        raise ValueError(f'Test set must contain {sorted(expected)}. Received {sorted(seen)}')
    if seen & training:
        raise ValueError('TRAIN/TEST LEAKAGE: one or more test questions appeared during training')


def score_pairs(rows, model_checkpoint, max_length, batch_size):
    torch = configure_cpu()
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    t0=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(model_checkpoint)
    model=AutoModelForSequenceClassification.from_pretrained(model_checkpoint)
    if model.config.num_labels != 1:
        raise ValueError('Expected model with one ranking logit')
    model.to('cpu').eval()
    load_seconds=time.perf_counter()-t0
    t0=time.perf_counter()
    scores={}
    with torch.inference_mode():
        for start in range(0,len(rows),batch_size):
            batch=rows[start:start+batch_size]
            tokens=tokenizer([r['query'] for r in batch],
                             [r['review_text'] for r in batch],
                             padding=True,truncation=True,max_length=max_length,
                             return_tensors='pt')
            logits=model(**tokens).logits.reshape(-1).tolist()
            for row,score in zip(batch,logits):
                if not math.isfinite(float(score)):
                    raise ValueError('Nonfinite reranker score')
                scores[(row['query_id'],row['review_id'])]=float(score)
    score_seconds=time.perf_counter()-t0
    del model,tokenizer
    gc.collect()
    return scores,{'load_seconds':round(load_seconds,3),'pair_scoring_seconds':round(score_seconds,3),
                   'num_pairs':len(rows),'pairs_per_second':round(len(rows)/max(score_seconds,1e-9),2)}


def compile_comparison(rows, ranked, scores_pretrained, scores_finetuned, k=10):
    by_q=defaultdict(list)
    for r in rows:
        by_q[r['query_id']].append(r)
    methods=('bm25','faiss_flat','hybrid_rrf','pretrained_crossencoder','finetuned_crossencoder')
    metrics=[]
    for qid,items in sorted(by_q.items()):
        q_ranks=ranked.get(qid)
        if q_ranks is None:
            raise ValueError(f'Missing retrieval rankings for {qid}')
        grades={r['review_id']:int(r['relevance_0_1_2']) for r in items}
        judged=set(grades)
        # Same candidate pool for BOTH cross-encoder comparisons.
        pool=sorted({rid for ordered in q_ranks.values() for rid in ordered})
        if judged != set(pool):
            raise ValueError(f'Judged pool does not match ranked union for {qid}: '
                             f'{len(judged)} labels vs {len(pool)} candidates')
        orders={m:q_ranks[m] for m in ('bm25','faiss_flat','hybrid_rrf')}
        orders['pretrained_crossencoder']=sorted(pool,key=lambda rid:(-scores_pretrained[(qid,rid)],rid))
        orders['finetuned_crossencoder']=sorted(pool,key=lambda rid:(-scores_finetuned[(qid,rid)],rid))
        for method in methods:
            values=metrics_at_k(orders[method],grades,k)
            metrics.append({'query_id':qid,'method':method,'k':k,**values})
    return metrics


def summarise(records):
    groups=defaultdict(list)
    for rec in records:
        groups[rec['method']].append(rec)
    out={}
    for method,rows in sorted(groups.items()):
        summary={'queries':len(rows),'zero_relevant_queries':sum(not r['has_relevant'] for r in rows)}
        for key in ('precision_at_k','mrr_at_k','ndcg_at_k','pooled_recall_at_k'):
            values=[r[key] for r in rows if r[key] is not None]
            summary[key]=round(sum(values)/len(values),5) if values else None
        out[method]=summary
    return out


def evaluate(labels, rankings, trained_dir, output_dir, k=10, batch_size=8):
    if k <= 0 or batch_size <= 0:
        raise ValueError('k and batch_size must be positive')
    trained_dir=Path(trained_dir)
    meta=json.loads((trained_dir/'training_metadata.json').read_text(encoding='utf-8'))
    human=labeled_data(labels)
    verify_test_split(human,meta)
    q_ranks=read_rankings(rankings)
    if set(q_ranks)!=set(meta['held_out_test_query_ids']):
        raise ValueError('Rankings must cover exactly the held-out test query IDs')
    # Verify mapping and all metadata BEFORE downloading models.
    for qid in q_ranks:
        if not {'bm25','faiss_flat','hybrid_rrf'} <= set(q_ranks[qid]):
            raise ValueError(f'One or more retrieval baselines missing for {qid}')
        pool={rid for ranking in q_ranks[qid].values() for rid in ranking}
        labeled={row['review_id'] for row in human if row['query_id']==qid}
        if pool!=labeled:
            raise ValueError(f'Missing or extra labels for {qid}')
    print('Held-out test: Q07-Q12. Confirmed no overlap with train or validation.')
    print('Comparing the pretrained and fine-tuned cross-encoders over IDENTICAL candidate pools.')
    pre,pre_time=score_pairs(human,meta['pretrained_checkpoint'],meta['max_length'],batch_size)
    tuned,tuned_time=score_pairs(human,str(trained_dir/'model'),meta['max_length'],batch_size)
    detailed=compile_comparison(human,q_ranks,pre,tuned,k)
    overview=summarise(detailed)
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'metrics_by_query.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['query_id','method','k','precision_at_k',
                                       'mrr_at_k','ndcg_at_k','pooled_recall_at_k','has_relevant'])
        w.writeheader();w.writerows(detailed)
    manifest={
      'evaluation':'held-out 6-query SINGLE-ANNOTATOR pilot; NOT final research estimates',
      'test_query_ids':sorted(set(r['query_id'] for r in human)),
      'train_query_ids':meta['train_query_ids'],
      'validation_query_ids':meta['validation_query_ids'],
      'judged_pairs':len(human),'labels_sha256':sha256_file(labels),
      'rankings_sha256':sha256_file(rankings),
      'k':k,'comparison':overview,
      'timings':{'pretrained':pre_time,'fine_tuned':tuned_time},
      'limitations':[
          'Only six held-out questions and one human annotator',
          'Candidate pool was constructed from BM25, FAISS, and hybrid top-10 results',
          'Cross-encoders rerank the judged union: larger candidate access than each individual top-10 retrieval baseline',
          'Pooled Recall@k is not complete-corpus Recall@k',
          'Do not tune on Q07-Q12; expand benchmark for final evaluation'
      ]
    }
    (out/'metrics_summary.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(overview,indent=2))
    print(f'\nSaved measurements in {out}')
    return manifest


def main():
    p=argparse.ArgumentParser(description='Measure reranker quality on unseen Q07-Q12 questions')
    p.add_argument('--labels',default='results/annotation_holdout/annotator_A_labeled.csv')
    p.add_argument('--rankings',default='results/annotation_holdout/rankings_private.csv')
    p.add_argument('--trained-dir',default='models/reranker_pilot')
    p.add_argument('--output-dir',default='results/reranker_pilot')
    p.add_argument('--k',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=8)
    args=p.parse_args()
    evaluate(args.labels,args.rankings,args.trained_dir,args.output_dir,args.k,args.batch_size)


if __name__=='__main__':
    main()
