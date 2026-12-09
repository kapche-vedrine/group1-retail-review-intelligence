"""Blinded human-labeling benchmark and honest evaluation for Group 1 retrieval.

Usage:
  python -m src.annotation_pipeline prepare --limit-queries 6 --top-k 10
  # Have two annotators independently fill their CSVs (0, 1, 2).
  python -m src.annotation_pipeline merge
  # Resolve disagreements by editing final_labels.csv.
  python -m src.annotation_pipeline evaluate

Review texts and human working sheets remain LOCAL: do not commit them to GitHub.
"""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.hybrid_search import HybridRetriever

ANNOTATION_COLUMNS = ['query_id', 'category', 'query', 'review_id', 'parent_asin',
                      'rating', 'review_text', 'relevance_0_1_2', 'reason_optional']
RANKING_COLUMNS = ['query_id', 'method', 'rank', 'review_id', 'model_score']


def write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def validate_grade(value):
    if str(value).strip() not in ('0', '1', '2'):
        raise ValueError(f'Expected a relevance grade of 0, 1, or 2, got {value!r}. '
                         'Complete both annotators\' labels first.')
    return int(value)


def cohen_kappa(labels_a, labels_b):
    """Unweighted agreement-corrected kappa for categorical grades 0/1/2."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError('Need equally sized, nonempty lists of labels')
    n = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    count_a, count_b = Counter(labels_a), Counter(labels_b)
    expected = sum(count_a[g] * count_b[g] for g in (0, 1, 2)) / (n * n)
    return None if abs(expected - 1) < 1e-12 else (observed - expected) / (1 - expected)


def prepare(index_dir, input_csv, queries_file, output_dir, top_k=10, pool_k=30,
            limit_queries=0, seed=42):
    if top_k < 1 or pool_k < top_k:
        raise ValueError('Need 0 < top_k <= pool_k')
    queries = json.loads(Path(queries_file).read_text(encoding='utf-8'))
    if limit_queries > 0:
        queries = queries[:limit_queries]
    if not queries or len({q['query_id'] for q in queries}) != len(queries):
        raise ValueError('Queries must be nonempty and have unique query IDs')
    retriever = HybridRetriever(input_csv, index_dir)
    annotation_rows, ranking_rows = [], []
    rng = random.Random(seed)
    for number, item in enumerate(queries, 1):
        result = retriever.search(item['query'], top_k=top_k, pool_k=pool_k)
        candidates_by_method = {
            'bm25': [(row, score) for row, score in result['bm25'][:top_k]],
            'faiss_flat': [(row, score) for row, score in result['faiss'][:top_k]],
            'hybrid_rrf': [(r['review'], r['score']) for r in result['hybrid'][:top_k]],
        }
        pool = {}
        for method, candidates in candidates_by_method.items():
            for rank, (row, score) in enumerate(candidates, 1):
                rid = row['review_id']
                pool[rid] = row
                ranking_rows.append({
                    'query_id': item['query_id'], 'method': method,
                    'rank': rank, 'review_id': rid,
                    'model_score': f'{float(score):.8f}',
                })
        ids = sorted(pool)
        rng.shuffle(ids)
        for rid in ids:
            row = pool[rid]
            annotation_rows.append({
                'query_id': item['query_id'], 'category': item['category'],
                'query': item['query'], 'review_id': rid,
                'parent_asin': row['parent_asin'], 'rating': row['rating'],
                'review_text': row['review_text'], 'relevance_0_1_2': '',
                'reason_optional': '',
            })
        print(f'{number:>2}. {item["query_id"]} — {len(pool)} distinct candidate reviews')
    out = Path(output_dir)
    write_csv(out / 'annotator_A.csv', annotation_rows, ANNOTATION_COLUMNS)
    write_csv(out / 'annotator_B.csv', annotation_rows, ANNOTATION_COLUMNS)
    write_csv(out / 'rankings_private.csv', ranking_rows, RANKING_COLUMNS)
    (out / 'benchmark_config.json').write_text(json.dumps({
        'queries_file': str(queries_file), 'number_queries': len(queries),
        'top_k': top_k, 'pool_k': pool_k, 'seed': seed,
        'methods': ['bm25', 'faiss_flat', 'hybrid_rrf'],
        'protocol': 'blind pooled annotation; independent ratings; adjudicate disagreements',
    }, indent=2), encoding='utf-8')
    print(f'\nCreated {len(annotation_rows)} query-review pairs, '
          f'{len(ranking_rows)} ranked entries in {out}')
    print('Annotators must NOT see rankings_private.csv or each other\'s labels.')
    return annotation_rows, ranking_rows


def _index_annotations(rows):
    indexed = {}
    for row in rows:
        key = (row['query_id'], row['review_id'])
        if key in indexed:
            raise ValueError(f'Duplicate annotation {key}')
        indexed[key] = row
    return indexed


def merge_labels(file_a, file_b, output_dir):
    a, b = _index_annotations(read_csv(file_a)), _index_annotations(read_csv(file_b))
    if set(a) != set(b):
        raise ValueError('Annotators did not label the same query-review pairs')
    ordered_keys = list(a)
    final_rows, disagreements, labels_a, labels_b = [], [], [], []
    for key in ordered_keys:
        x, y = a[key], b[key]
        if x['query'] != y['query'] or x['review_text'] != y['review_text']:
            raise ValueError('Annotation source text changed; start again')
        ga = validate_grade(x.get('relevance_0_1_2', ''))
        gb = validate_grade(y.get('relevance_0_1_2', ''))
        labels_a.append(ga)
        labels_b.append(gb)
        row = dict(x)
        row['annotator_A'] = ga
        row['annotator_B'] = gb
        row['relevance_0_1_2'] = ga if ga == gb else ''
        row['reason_optional'] = ''
        final_rows.append(row)
        if ga != gb:
            disagreements.append(row)
    fields = ANNOTATION_COLUMNS + ['annotator_A', 'annotator_B']
    out = Path(output_dir)
    write_csv(out / 'final_labels.csv', final_rows, fields)
    write_csv(out / 'disagreements.csv', disagreements, fields)
    kappa = cohen_kappa(labels_a, labels_b)
    summary = {
        'annotated_pairs': len(final_rows), 'disagreements': len(disagreements),
        'raw_agreement': sum(x == y for x, y in zip(labels_a, labels_b)) / len(labels_a),
        'cohen_kappa': kappa,
    }
    (out / 'agreement.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Resolve disagreements in final_labels.csv (relevance_0_1_2) before evaluation.')
    return summary


def retrieval_metrics(ranked_ids, relevance_by_id, k):
    """Metrics for a single question. Grade 2 counts as fully relevant."""
    if k <= 0:
        raise ValueError('k must be positive')
    ids = ranked_ids[:k]
    missing = [rid for rid in ids if rid not in relevance_by_id]
    if missing:
        raise ValueError('Missing human judgments for ranked IDs: ' + ', '.join(missing[:3]))
    grades = [relevance_by_id[rid] for rid in ids]
    full_relevant = sum(g == 2 for g in grades)
    precision = full_relevant / k
    mrr = next((1.0 / (i + 1) for i, g in enumerate(grades) if g == 2), 0.0)
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))
    ideal = sorted(relevance_by_id.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    ndcg = dcg / idcg if idcg else 0.0
    total_pooled = sum(v == 2 for v in relevance_by_id.values())
    pooled_recall = full_relevant / total_pooled if total_pooled else None
    return {'precision_at_k': precision, 'mrr_at_k': mrr,
            'ndcg_at_k': ndcg, 'pooled_recall_at_k': pooled_recall,
            'pool_has_relevant': total_pooled > 0}


def evaluate(labels_file, rankings_file, output_dir, k=10):
    labels, rankings = read_csv(labels_file), read_csv(rankings_file)
    human = defaultdict(dict)
    for r in labels:
        g = validate_grade(r['relevance_0_1_2'])
        human[r['query_id']][r['review_id']] = g
    ranked = defaultdict(list)
    for r in rankings:
        key = (r['method'], r['query_id'])
        ranked[key].append((int(r['rank']), r['review_id']))
    if not ranked:
        raise ValueError('No rankings available')
    records = []
    for (method, qid), positions in sorted(ranked.items()):
        positions.sort()
        metrics = retrieval_metrics([rid for _, rid in positions], human[qid], k)
        records.append({'method': method, 'query_id': qid, **metrics})
    out = Path(output_dir)
    cols = ['method', 'query_id', 'precision_at_k', 'mrr_at_k',
            'ndcg_at_k', 'pooled_recall_at_k', 'pool_has_relevant']
    write_csv(out / 'metrics_by_query.csv', records, cols)
    methods = sorted({r['method'] for r in records})
    summary = {}
    for method in methods:
        subset = [r for r in records if r['method'] == method]
        summary[method] = {
            'number_queries': len(subset),
            'precision_at_k': sum(r['precision_at_k'] for r in subset) / len(subset),
            'mrr_at_k': sum(r['mrr_at_k'] for r in subset) / len(subset),
            'ndcg_at_k': sum(r['ndcg_at_k'] for r in subset) / len(subset),
            'pooled_recall_at_k': (
                sum(r['pooled_recall_at_k'] for r in subset if r['pooled_recall_at_k'] is not None)
                / sum(r['pooled_recall_at_k'] is not None for r in subset)
                if any(r['pooled_recall_at_k'] is not None for r in subset) else None
            ),
            'zero_relevant_queries': sum(not r['pool_has_relevant'] for r in subset),
        }
    (out / 'metrics_summary.json').write_text(json.dumps({
        'k': k, 'warning': 'Recall is relative to pooled judgments, not full-corpus recall.',
        'results': summary,
    }, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('NOTE: Pooled Recall@k is not complete-corpus Recall@k.')
    return summary


def main():
    parser = argparse.ArgumentParser(description='Group 1 annotation and evaluation')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--input', type=Path, default=Path('data/processed/reviews_10k.csv'))
    p.add_argument('--index-dir', type=Path, default=Path('data/indexes/all_beauty_10k'))
    p.add_argument('--queries', type=Path, default=Path('docs/evaluation_queries.json'))
    p.add_argument('--output-dir', type=Path, default=Path('results/annotation'))
    p.add_argument('--top-k', type=int, default=10)
    p.add_argument('--pool-k', type=int, default=30)
    p.add_argument('--limit-queries', type=int, default=6)
    p.add_argument('--seed', type=int, default=42)
    m = sub.add_parser('merge')
    m.add_argument('--a', type=Path, default=Path('results/annotation/annotator_A.csv'))
    m.add_argument('--b', type=Path, default=Path('results/annotation/annotator_B.csv'))
    m.add_argument('--output-dir', type=Path, default=Path('results/annotation'))
    e = sub.add_parser('evaluate')
    e.add_argument('--labels', type=Path, default=Path('results/annotation/final_labels.csv'))
    e.add_argument('--rankings', type=Path, default=Path('results/annotation/rankings_private.csv'))
    e.add_argument('--output-dir', type=Path, default=Path('results/annotation'))
    e.add_argument('--k', type=int, default=10)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.index_dir, args.input, args.queries, args.output_dir,
                args.top_k, args.pool_k, args.limit_queries, args.seed)
    elif args.command == 'merge':
        merge_labels(args.a, args.b, args.output_dir)
    else:
        evaluate(args.labels, args.rankings, args.output_dir, args.k)


if __name__ == '__main__':
    main()
