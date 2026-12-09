"""Shared, dependency-light data and metric utilities for Group 1 reranker experiments."""

import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

GRADE_COL = 'relevance_0_1_2'
REQUIRED = {'query_id', 'query', 'review_id', 'review_text', GRADE_COL}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def labeled_data(path):
    with Path(path).open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing columns in {path}: {sorted(missing)}')
        rows = list(reader)
    if not rows:
        raise ValueError('No labeled rows found')
    pairs = set()
    for row in rows:
        grade = (row[GRADE_COL] or '').strip()
        if grade not in ('0', '1', '2'):
            raise ValueError(f'Every pair must have a human grade of 0,1,2. Missing/invalid for {row["query_id"]} / {row["review_id"]}')
        if not (row['query'].strip() and row['review_text'].strip()):
            raise ValueError('Blank question or review in labels')
        key = (row['query_id'], row['review_id'])
        if key in pairs:
            raise ValueError(f'Duplicate labeled pair: {key}')
        pairs.add(key)
    return rows


def select_queries(rows, ids):
    selected = [r for r in rows if r['query_id'] in set(ids)]
    if set(r['query_id'] for r in selected) != set(ids):
        raise ValueError(f'Missing required query IDs: {set(ids)-{r["query_id"] for r in selected}}')
    return selected


def target_from_grade(grade):
    """Use graded labels as weak binary targets: 0 -> 0.0, 1 -> .5, 2 -> 1.0."""
    return int(grade) / 2.0


def read_rankings(path):
    ranked = defaultdict(dict)
    with Path(path).open('r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        needed = {'query_id', 'method', 'rank', 'review_id'}
        if needed - set(reader.fieldnames or []):
            raise ValueError('Rankings CSV is missing required columns')
        for row in reader:
            qid, method, rid = row['query_id'], row['method'], row['review_id']
            rank = int(row['rank'])
            if rank < 1:
                raise ValueError('Ranks must be positive')
            ranks = ranked[qid].setdefault(method, {})
            if rank in ranks:
                raise ValueError(f'Duplicate rank in {qid} {method}')
            ranks[rank] = rid
    return {qid: {method: [ranks[n] for n in sorted(ranks)]
                  for method, ranks in group.items()}
            for qid, group in ranked.items()}


def rrf_union(group, rrf_k=60):
    """Fuse available method rankings and score the entire judged union (same pool for all methods)."""
    if rrf_k <= 0:
        raise ValueError('rrf_k must be positive')
    sources = [method for method in ('bm25', 'faiss_flat') if method in group]
    if not sources:
        raise ValueError('No BM25 or FAISS methods available')
    scores = defaultdict(float)
    for method in sources:
        for rank, rid in enumerate(group[method], 1):
            scores[rid] += 1.0 / (rrf_k + rank)
    return sorted(scores, key=lambda rid: (-scores[rid], rid))


def metrics_at_k(order, grades, k=10):
    """Evaluate only judged candidates; graded nDCG and binary P/MRR.

    Pooled recall is relative to observed judged pool, not the full corpus.
    """
    if k <= 0:
        raise ValueError('k must be > 0')
    missing = [rid for rid in order[:k] if rid not in grades]
    if missing:
        raise ValueError(f'Unlabeled search result(s): {missing[:3]}')
    g = [grades[rid] for rid in order[:k]]
    p = sum(v == 2 for v in g) / k
    mrr = next((1.0 / (i + 1) for i, v in enumerate(g) if v == 2), 0.0)
    dcg = sum((2 ** v - 1) / math.log2(i + 2) for i,v in enumerate(g))
    best = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** v - 1) / math.log2(i + 2) for i,v in enumerate(best))
    recall_den = sum(v == 2 for v in grades.values())
    return {'precision_at_k': p, 'mrr_at_k': mrr,
            'ndcg_at_k': (dcg / idcg if idcg else 0.0),
            'pooled_recall_at_k': (sum(v == 2 for v in g) / recall_den if recall_den else None),
            'has_relevant': bool(recall_den)}


def configure_cpu():
    """Avoid excessive threading and the macOS FAISS / PyTorch OpenMP issue."""
    import os
    import torch  # Keep torch import before any FAISS import.
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(name, '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    torch.set_num_threads(1)
    return torch
