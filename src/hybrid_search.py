"""Group 1: Reciprocal Rank Fusion (RRF) of BM25 and MiniLM+FAISS results.

Designed to work with the existing Phase 2B files without rebuilding FAISS.
Python 3.11. All timings exclude model-loading/setup time.
"""

import argparse
import json
import time
from pathlib import Path

from src.bm25_search import BM25, load_reviews
from src.semantic_search import SemanticSearcher, sha256_file


def reciprocal_rank_fusion(rankings, rrf_k=60, top_k=10):
    """Return ranked list of review records from named candidate rankings.

    rankings: dict of method -> [(review_row, uncalibrated_score), ...].
    RRF uses ranks, not raw BM25/cosine scores, which have different scales.
    """
    if rrf_k <= 0 or top_k <= 0:
        raise ValueError('rrf_k and top_k must be positive')
    scores, rows, rank_provenance = {}, {}, {}
    for method, candidates in rankings.items():
        encountered = set()
        for rank, (review, _) in enumerate(candidates, 1):
            rid = review['review_id']
            if not rid or rid in encountered:
                continue
            encountered.add(rid)
            rows[rid] = review
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
            rank_provenance.setdefault(rid, {})[method] = rank
    sorted_ids = sorted(scores, key=lambda rid: (-scores[rid], rid))[:top_k]
    return [
        {'review': rows[rid], 'score': scores[rid],
         'ranks': rank_provenance[rid], 'rank': i}
        for i, rid in enumerate(sorted_ids, 1)
    ]


class HybridRetriever:
    def __init__(self, input_csv, index_dir='data/indexes/all_beauty_10k',
                 faiss_method='flat', rrf_k=60):
        self.input_csv = Path(input_csv)
        self.index_dir = Path(index_dir)
        manifest = json.loads((self.index_dir / 'manifest.json').read_text(encoding='utf-8'))
        if sha256_file(self.input_csv) != manifest['source_csv_sha256']:
            raise ValueError('CSV does not match FAISS index; rebuild index or use original CSV')
        self.rows = load_reviews(self.input_csv)
        self.bm25 = BM25(self.rows)
        self.semantic = SemanticSearcher(self.index_dir, method=faiss_method)
        if len(self.rows) != len(self.semantic.rows):
            raise ValueError('BM25 and FAISS document counts differ')
        self.rrf_k = rrf_k
        self.faiss_method = faiss_method

    def search(self, query, top_k=5, pool_k=30):
        if top_k <= 0 or pool_k < top_k:
            raise ValueError('Require 0 < top_k <= pool_k')
        if not query.strip():
            raise ValueError('Query must not be blank')
        start = time.perf_counter()
        bm25_candidates = self.bm25.search(query, pool_k)
        bm25_ms = (time.perf_counter() - start) * 1000
        sem = self.semantic.search(query, pool_k)
        faiss_candidates = [(item['review'], item['score']) for item in sem['results']]
        start = time.perf_counter()
        fused = reciprocal_rank_fusion(
            {'bm25': bm25_candidates, 'faiss_' + self.faiss_method: faiss_candidates},
            rrf_k=self.rrf_k, top_k=top_k)
        fusion_ms = (time.perf_counter() - start) * 1000
        return {
            'query': query,
            'bm25': bm25_candidates,
            'faiss': faiss_candidates,
            'hybrid': fused,
            'timings_ms': {
                'bm25_search': bm25_ms,
                'query_embedding': sem['query_embedding_ms'],
                'faiss_index_search': sem['faiss_search_ms'],
                'fusion': fusion_ms,
                'retrieval_total_excluding_model_load': bm25_ms + sem['query_total_ms'] + fusion_ms,
            }
        }


def main():
    p = argparse.ArgumentParser(description='Hybrid RRF review retrieval')
    p.add_argument('--input', type=Path, default=Path('data/processed/reviews_10k.csv'))
    p.add_argument('--index-dir', type=Path, default=Path('data/indexes/all_beauty_10k'))
    p.add_argument('--query', required=True)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--pool-k', type=int, default=30)
    p.add_argument('--method', choices=['flat', 'hnsw'], default='flat')
    p.add_argument('--rrf-k', type=int, default=60)
    args = p.parse_args()
    model = HybridRetriever(args.input, args.index_dir, args.method, args.rrf_k)
    result = model.search(args.query, top_k=args.top_k, pool_k=args.pool_k)
    print(f'\nQuery: {result["query"]} | RRF fusion of BM25 and FAISS {args.method}')
    for key, value in result['timings_ms'].items():
        print(f'{key}: {value:.2f} ms')
    for item in result['hybrid']:
        r = item['review']
        preview = ' '.join(r['review_text'].split())[:250]
        print(f'\n{item["rank"]}. RRF={item["score"]:.5f} | Rating={r["rating"]} | '
              f'Product={r["parent_asin"]} | SourceRanks={item["ranks"]}')
        print(f'   Review ID: {r["review_id"]}')
        print('   ' + preview)


if __name__ == '__main__':
    main()
