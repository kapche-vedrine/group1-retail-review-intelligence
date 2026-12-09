"""Reproducible, dependency-free BM25 baseline for the Group 1 review dataset.

Usage:
    python -m src.bm25_search --input data/processed/reviews_10k.csv \
        --query 'skin irritation redness' --top-k 5

This intentionally rebuilds an in-memory index on each invocation, appropriate
for the 10k-review development sample. Benchmark persistent or FAISS indexes later.
"""

import argparse
import csv
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path


TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def tokenize(text):
    """Simple lowercase tokenization, fixed across all BM25 experiments."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25:
    """Okapi BM25 inverted index with standard IDF smoothing."""

    def __init__(self, documents, k1=1.5, b=0.75):
        if not (k1 > 0 and 0 <= b <= 1):
            raise ValueError("Requires k1 > 0 and 0 <= b <= 1")
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.n = len(self.documents)
        self.lengths = []
        self.postings = defaultdict(list)
        for doc_id, row in enumerate(self.documents):
            tokens = tokenize(row.get('review_text', '') or '')
            freqs = Counter(tokens)
            self.lengths.append(len(tokens))
            for term, freq in freqs.items():
                self.postings[term].append((doc_id, freq))
        self.avg_length = sum(self.lengths) / self.n if self.n else 0

    def search(self, query, top_k=5):
        if top_k < 1:
            raise ValueError('top_k must be a positive integer')
        if not self.n:
            return []
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            posting = self.postings.get(term, [])
            df = len(posting)
            if not df:
                continue
            idf = math.log1p((self.n - df + 0.5) / (df + 0.5))
            for doc_id, tf in posting:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[doc_id] / max(self.avg_length, 1))
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:top_k]
        return [(self.documents[doc_id], score) for doc_id, score in ranked]


def load_reviews(csv_file):
    with Path(csv_file).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required = {'review_id', 'parent_asin', 'rating', 'review_text'}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing columns: {", ".join(sorted(missing))}')
        return [r for r in reader if (r['review_text'] or '').strip()]


def run(csv_file, query, top_k=5):
    start = time.perf_counter()
    reviews = load_reviews(csv_file)
    model = BM25(reviews)
    build_time = time.perf_counter() - start
    start = time.perf_counter()
    results = model.search(query, top_k=top_k)
    query_time_ms = (time.perf_counter() - start) * 1000
    print(f'Documents indexed: {model.n:,}')
    print(f'Index construction: {build_time:.3f} seconds')
    print(f'Query time: {query_time_ms:.2f} ms (excluding index construction)')
    print(f'Query: {query}')
    print(f'Matches returned: {len(results)}')
    for i, (row, score) in enumerate(results, start=1):
        preview = ' '.join(row['review_text'].split())[:250]
        print(f'\n{i}. BM25={score:.3f} | Rating={row["rating"]} | Product={row["parent_asin"]}')
        print(f'   Review ID: {row["review_id"]}')
        print(f'   {preview}')
    if not results:
        print('No documents contain the query terms. Try different keywords.')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Search cleaned Amazon reviews with BM25.')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--query', required=True)
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    run(args.input, args.query, args.top_k)
