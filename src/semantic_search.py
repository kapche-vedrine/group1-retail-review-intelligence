"""Build and query persistent FAISS indexes over Group 1's cleaned reviews.

Install packages in requirements-phase2.txt before using this module.
Examples:
  python -m src.semantic_search build --input data/processed/reviews_10k.csv
  python -m src.semantic_search search --query 'rash after using lotion' --top-k 5
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
DEFAULT_INDEX_DIR = Path('data/indexes/all_beauty_10k')
REQUIRED_COLUMNS = {'review_id', 'parent_asin', 'rating', 'review_text'}


def _get_deps():
    """Load torch before FAISS to avoid known macOS OpenMP import-order crashes.

    This is especially important on Apple Silicon, where FAISS and PyTorch may
    bundle different OpenMP runtimes. Keep explicit threading conservative for
    the 10k development baseline. The environment can override these settings.
    """
    try:
        if platform.system() == 'Darwin':
            os.environ.setdefault('OMP_NUM_THREADS', '1')
            os.environ.setdefault('MKL_NUM_THREADS', '1')
            os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
            os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
        import torch  # IMPORTANT: import torch before faiss
        if platform.system() == 'Darwin':
            torch.set_num_threads(1)
        from sentence_transformers import SentenceTransformer
        import numpy as np
        import faiss
        if platform.system() == 'Darwin':
            faiss.omp_set_num_threads(1)
    except ImportError as exc:
        raise SystemExit(
            f'Missing Phase 2 dependency: {exc}. Install with: '
            'python -m pip install -r requirements-phase2.txt'
        ) from exc
    return faiss, np, SentenceTransformer


def _package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return 'unavailable'


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_reviews(csv_path):
    """Keep the same CSV order and stable review IDs used by the BM25 baseline."""
    with Path(csv_path).open('r', newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}')
        rows = [row for row in reader if (row.get('review_text') or '').strip()]
    if not rows:
        raise ValueError('No non-empty review records found')
    ids = [row['review_id'] for row in rows]
    if any(not identifier for identifier in ids):
        raise ValueError('Review IDs must not be empty')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate review IDs. Please rerun data preparation.')
    return rows


def _normalised_vectors(encoder, texts, batch_size, np, faiss, show_progress=False):
    vectors = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.ascontiguousarray(vectors, dtype='float32')
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError('Embedding model returned an unexpected array shape')
    if not np.all(np.isfinite(vectors)):
        raise ValueError('Embeddings contain NaN or infinite values')
    # The L2 normalisation makes inner product equivalent to cosine similarity.
    faiss.normalize_L2(vectors)
    return vectors


def build(input_path, index_dir=DEFAULT_INDEX_DIR, batch_size=32, hnsw_m=32,
          overwrite=False):
    if batch_size < 1 or hnsw_m < 2:
        raise ValueError('Require --batch-size >=1 and --hnsw-m >=2')
    index_dir = Path(index_dir)
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    index_dir.mkdir(parents=True, exist_ok=True)
    required_paths = [index_dir / name for name in ('reviews.jsonl', 'flat.faiss', 'hnsw.faiss', 'manifest.json')]
    if not overwrite and any(path.exists() for path in required_paths):
        raise FileExistsError('Index files already exist. Add --overwrite to rebuild the index.')

    start = time.perf_counter()
    rows = read_reviews(input_path)
    faiss, np, SentenceTransformer = _get_deps()
    print(f'Loaded {len(rows):,} reviews. Loading {MODEL_NAME} on CPU...')
    encoder = SentenceTransformer(MODEL_NAME, device='cpu')
    embedding_start = time.perf_counter()
    embeddings = _normalised_vectors(
        encoder, [row['review_text'] for row in rows], batch_size, np, faiss,
        show_progress=True,
    )
    embedding_seconds = time.perf_counter() - embedding_start
    dim = embeddings.shape[1]

    index_start = time.perf_counter()
    exact = faiss.IndexFlatIP(dim)
    exact.add(embeddings)
    approximate = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
    approximate.hnsw.efConstruction = 80
    approximate.hnsw.efSearch = 64
    approximate.add(embeddings)
    index_seconds = time.perf_counter() - index_start

    # Persist index IDs and their source rows in the exact order used by FAISS.
    # Use temporary paths for replace-on-success, reducing partial writes.
    for index, name in ((exact, 'flat.faiss'), (approximate, 'hnsw.faiss')):
        target = index_dir / name
        temporary = index_dir / (name + '.partial')
        faiss.write_index(index, str(temporary))
        temporary.replace(target)
    documents_file = index_dir / 'reviews.jsonl'
    temporary_docs = index_dir / 'reviews.jsonl.partial'
    with temporary_docs.open('w', encoding='utf-8') as writer:
        for row in rows:
            writer.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary_docs.replace(documents_file)
    manifest = {
        'built_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_csv_name': input_path.name,
        'source_csv_sha256': sha256_file(input_path),
        'documents_sha256': sha256_file(documents_file),
        'model': MODEL_NAME,
        'device': 'cpu',
        'documents': len(rows),
        'embedding_dimension': dim,
        'normalization': 'L2',
        'metric': 'inner_product_equivalent_to_cosine',
        'indexes': {'flat': 'flat.faiss', 'hnsw': 'hnsw.faiss'},
        'hnsw_M': hnsw_m,
        'hnsw_efConstruction': 80,
        'hnsw_efSearch_default': 64,
        'python': platform.python_version(),
        'packages': {p: _package_version(p) for p in
                     ('sentence-transformers', 'faiss-cpu', 'numpy', 'torch')},
        'encoding_seconds': round(embedding_seconds, 4),
        'index_construction_seconds': round(index_seconds, 4),
        'total_build_seconds': round(time.perf_counter() - start, 4),
    }
    temporary_manifest = index_dir / 'manifest.json.partial'
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    temporary_manifest.replace(index_dir / 'manifest.json')
    print('\nIndex build complete:')
    print(json.dumps({
        'documents': manifest['documents'], 'dimension': dim,
        'embedding_seconds': manifest['encoding_seconds'],
        'index_construction_seconds': manifest['index_construction_seconds'],
        'total_build_seconds': manifest['total_build_seconds'],
        'index_dir': str(index_dir),
    }, indent=2))
    return manifest


class SemanticSearcher:
    def __init__(self, index_dir=DEFAULT_INDEX_DIR, method='flat', ef_search=64):
        if method not in ('flat', 'hnsw'):
            raise ValueError("Method must be 'flat' or 'hnsw'")
        if ef_search < 1:
            raise ValueError('--ef-search must be positive')
        self.index_dir = Path(index_dir)
        self.manifest = json.loads((self.index_dir / 'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['model'] != MODEL_NAME:
            raise ValueError('Unexpected embedding model in manifest')
        doc_path = self.index_dir / 'reviews.jsonl'
        if sha256_file(doc_path) != self.manifest['documents_sha256']:
            raise ValueError('Stored review metadata changed. Rebuild the indexes.')
        with doc_path.open('r', encoding='utf-8') as reader:
            self.rows = [json.loads(line) for line in reader if line.strip()]
        if len(self.rows) != self.manifest['documents']:
            raise ValueError('Stored review count does not match manifest')
        self.faiss, self.np, SentenceTransformer = _get_deps()
        self.index = self.faiss.read_index(str(self.index_dir / self.manifest['indexes'][method]))
        if self.index.ntotal != len(self.rows) or self.index.d != self.manifest['embedding_dimension']:
            raise ValueError('Index dimensions/count mismatch. Rebuild indexes.')
        self.method = method
        if method == 'hnsw':
            self.index.hnsw.efSearch = ef_search
        self.encoder = SentenceTransformer(MODEL_NAME, device='cpu')

    def search(self, query, top_k=5):
        if top_k < 1:
            raise ValueError('top_k must be positive')
        if not query.strip():
            raise ValueError('Query cannot be blank')
        start = time.perf_counter()
        q = _normalised_vectors(self.encoder, [query], 1, self.np, self.faiss)
        embedding_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        scores, indexes = self.index.search(q, min(top_k, len(self.rows)))
        faiss_ms = (time.perf_counter() - start) * 1000
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indexes[0]), 1):
            if int(idx) < 0:
                continue
            results.append({'rank': rank, 'score': float(score), 'review': self.rows[int(idx)]})
        return {
            'method': self.method, 'query': query, 'results': results,
            'query_embedding_ms': embedding_ms, 'faiss_search_ms': faiss_ms,
            'query_total_ms': embedding_ms + faiss_ms,
        }


def print_result(result):
    print(f"\nMethod: {result['method']} | Query: {result['query']}")
    print(f"Embedding: {result['query_embedding_ms']:.2f} ms | "
          f"FAISS search: {result['faiss_search_ms']:.2f} ms | "
          f"Total query processing: {result['query_total_ms']:.2f} ms")
    for item in result['results']:
        row = item['review']
        snippet = ' '.join(row['review_text'].split())[:250]
        print(f"\n{item['rank']}. Cosine={item['score']:.3f} | Rating={row['rating']} "
              f"| Product={row['parent_asin']}")
        print(f"   Review ID: {row['review_id']}")
        print(f'   {snippet}')


def main():
    parser = argparse.ArgumentParser(description='MiniLM semantic search with persistent FAISS indexes')
    commands = parser.add_subparsers(dest='command', required=True)
    build_p = commands.add_parser('build')
    build_p.add_argument('--input', type=Path, required=True)
    build_p.add_argument('--index-dir', type=Path, default=DEFAULT_INDEX_DIR)
    build_p.add_argument('--batch-size', type=int, default=32)
    build_p.add_argument('--hnsw-m', type=int, default=32)
    build_p.add_argument('--overwrite', action='store_true')
    search_p = commands.add_parser('search')
    search_p.add_argument('--index-dir', type=Path, default=DEFAULT_INDEX_DIR)
    search_p.add_argument('--query', required=True)
    search_p.add_argument('--top-k', type=int, default=5)
    search_p.add_argument('--method', choices=['flat', 'hnsw'], default='flat')
    search_p.add_argument('--ef-search', type=int, default=64)
    args = parser.parse_args()
    if args.command == 'build':
        build(args.input, args.index_dir, args.batch_size, args.hnsw_m, args.overwrite)
    else:
        searcher = SemanticSearcher(args.index_dir, args.method, args.ef_search)
        print_result(searcher.search(args.query, args.top_k))


if __name__ == '__main__':
    main()
