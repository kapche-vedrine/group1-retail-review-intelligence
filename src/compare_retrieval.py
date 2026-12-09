"""Show BM25 and FAISS results side-by-side; log candidate rankings for annotation.

This produces candidate reviews, not human relevance judgments or model accuracy.
"""

import argparse
import csv
import json
import time
from pathlib import Path

from src.bm25_search import BM25, load_reviews
from src.semantic_search import MODEL_NAME, SemanticSearcher, sha256_file


def compare(input_csv, index_dir, queries, top_k=5, output=Path('results/retrieval_candidates.csv')):
    input_csv, index_dir, output = map(Path, (input_csv, index_dir, output))
    manifest = json.loads((index_dir / 'manifest.json').read_text(encoding='utf-8'))
    if sha256_file(input_csv) != manifest['source_csv_sha256']:
        raise ValueError('CSV does not match the dataset indexed by FAISS. Rebuild the indexes.')
    rows = load_reviews(input_csv)
    if len(rows) != manifest['documents']:
        raise ValueError('BM25 and FAISS have different document counts')
    start = time.perf_counter()
    bm25 = BM25(rows)
    bm25_build_s = time.perf_counter() - start
    semantic = SemanticSearcher(index_dir, 'flat')
    records = []
    print(f'Dataset: {len(rows):,} reviews | Encoder: {MODEL_NAME}')
    print(f'BM25 build time: {bm25_build_s:.3f}s (excluded from query timings)')
    for query in queries:
        start = time.perf_counter()
        bm25_results = bm25.search(query, top_k)
        bm25_ms = (time.perf_counter() - start) * 1000
        sem_result = semantic.search(query, top_k)
        print(f'\nQUERY: {query}')
        print(f'BM25 query={bm25_ms:.2f}ms; semantic query+embedding='
              f'{sem_result["query_total_ms"]:.2f}ms (FAISS alone='
              f'{sem_result["faiss_search_ms"]:.2f}ms)')
        for method, candidates in (
            ('bm25', [(row, score) for row, score in bm25_results]),
            ('faiss_flat', [(r['review'], r['score']) for r in sem_result['results']]),
        ):
            ids = []
            for rank, (row, score) in enumerate(candidates, 1):
                ids.append(row['review_id'])
                records.append({
                    'query': query,
                    'method': method,
                    'rank': rank,
                    'review_id': row['review_id'],
                    'parent_asin': row['parent_asin'],
                    'rating': row['rating'],
                    'score': f'{float(score):.6f}',
                    'review_text': row['review_text'],
                    'human_relevance_0_1_2': '',
                })
            print(f'  {method}: {", ".join(ids)}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'query', 'method', 'rank', 'review_id', 'parent_asin', 'rating', 'score',
            'review_text', 'human_relevance_0_1_2'
        ])
        writer.writeheader()
        writer.writerows(records)
    print(f'\nSaved candidates for later human annotation: {output}')
    print('No precision or recall is claimed until independent relevance labels exist.')
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--index-dir', type=Path, default=Path('data/indexes/all_beauty_10k'))
    parser.add_argument('--query', action='append', required=True, help='Repeat this flag for multiple queries')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Path('results/retrieval_candidates.csv'))
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error('--top-k must be positive')
    compare(args.input, args.index_dir, args.query, args.top_k, args.output)


if __name__ == '__main__':
    main()
