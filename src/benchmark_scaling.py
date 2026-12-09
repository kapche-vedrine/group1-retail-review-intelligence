"""Group 1 Phase 5A: reproducible retrieval scaling experiment.

Uses the previously built all_beauty_10k/flat.faiss file to reconstruct existing
384-d embeddings. Never calls encode() on customer reviews again. Builds *new*
subset indexes with identical review rows for BM25, exact FAISS, approximate
FAISS, and hybrid RRF, then reports latency, index size, and ANN overlap.

Usage (from the group1_retail_rag folder; venv activated):
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
python -m src.benchmark_scaling --sizes 1000 3000 9994 --repeats 5
"""

import argparse
import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


def load_queries(path):
    with Path(path).open('r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError('The queries file must be a JSON list')
    results = []
    seen = set()
    for item in data:
        qid = item.get('query_id', '')
        query = item.get('query', '')
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError('Each query needs a unique nonblank query_id')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Each query needs nonblank text')
        seen.add(qid)
        results.append((qid, query))
    if not results:
        raise ValueError('Query list must not be empty')
    return results


def choose_sizes(sizes, corpus_size):
    if not sizes:
        raise ValueError('Provide at least one size')
    values = sorted(set(sizes))
    if any(n <= 0 or n > corpus_size for n in values):
        raise ValueError(f'Each size must be from 1 through {corpus_size}')
    return values


def summary_ms(values):
    if not values:
        raise ValueError('Cannot summarize empty measurements')
    sorted_values = sorted(values)
    # Nearest-rank percentile: robust and independent of extra libraries.
    import math
    p95_index = max(0, math.ceil(.95 * len(sorted_values)) - 1)
    return round(statistics.median(sorted_values), 4), round(sorted_values[p95_index], 4)


def top_ids_from_faiss(index, query_vector, rows, k):
    _, ids = index.search(query_vector, min(k, len(rows)))
    return [rows[int(i)]['review_id'] for i in ids[0] if int(i) >= 0]


def overlap_fraction(retrieved, reference):
    if not reference:
        return 0.0
    return len(set(retrieved).intersection(reference)) / len(set(reference))


def _time_one(call):
    start = time.perf_counter_ns()
    result = call()
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    return result, elapsed_ms


def _write_csv(path, rows, columns):
    with Path(path).open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(csv_path, index_dir, queries_file, sizes, repeats, warmup, top_k, out_dir):
    if repeats < 1 or warmup < 0 or top_k < 1:
        raise ValueError('--repeats and --top-k must be positive; --warmup >= 0')

    # IMPORTANT: semantic_search._get_deps imports torch BEFORE FAISS to avoid
    # macOS segmentation faults that appeared earlier in Group 1's project.
    from src.semantic_search import _get_deps, read_reviews, sha256_file, MODEL_NAME
    from src.bm25_search import BM25
    from src.hybrid_search import reciprocal_rank_fusion

    csv_path, index_dir, out_dir = Path(csv_path), Path(index_dir), Path(out_dir)
    manifest = json.loads((index_dir / 'manifest.json').read_text(encoding='utf-8'))
    if sha256_file(csv_path) != manifest['source_csv_sha256']:
        raise ValueError('The CSV differs from the original FAISS build. Do not mix corpora.')
    rows = read_reviews(csv_path)
    if len(rows) != manifest['documents']:
        raise ValueError('The CSV and FAISS manifest have different document counts')
    if manifest['model'] != MODEL_NAME:
        raise ValueError('Unexpected embedding model')
    sizes = choose_sizes(sizes, len(rows))
    queries = load_queries(queries_file)
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss, np, SentenceTransformer = _get_deps()
    faiss.omp_set_num_threads(1)
    original = faiss.read_index(str(index_dir / 'flat.faiss'))
    if original.ntotal != len(rows):
        raise ValueError('FAISS document count does not match CSV')
    if original.d != manifest['embedding_dimension']:
        raise ValueError('FAISS embedding dimension does not match manifest')
    # A Flat index can reconstruct the exact stored document embeddings.
    vectors = np.ascontiguousarray(original.reconstruct_n(0, len(rows)), dtype='float32')
    print(f'Loaded {len(rows):,} reviews and their stored {vectors.shape[1]}-dimensional vectors.')
    print('Loading MiniLM for query embeddings; customer-review embeddings are reused.')
    encoder = SentenceTransformer(MODEL_NAME, device='cpu')
    q_start = time.perf_counter()
    query_vectors = encoder.encode(
        [q for _, q in queries], batch_size=8, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True)
    query_embeddings_s = time.perf_counter() - q_start
    query_vectors = np.ascontiguousarray(query_vectors, dtype='float32')
    faiss.normalize_L2(query_vectors)

    raw, summaries = [], []
    for count in sizes:
        print(f'\nBenchmarking {count:,} reviews...')
        subset = rows[:count]
        vec = np.ascontiguousarray(vectors[:count])
        t = time.perf_counter()
        bm25 = BM25(subset)
        bm25_build_s = time.perf_counter() - t
        flat = faiss.IndexFlatIP(vectors.shape[1])
        t = time.perf_counter()
        flat.add(vec)
        flat_build_s = time.perf_counter() - t
        hnsw = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = 80
        hnsw.hnsw.efSearch = 64
        t = time.perf_counter()
        hnsw.add(vec)
        hnsw_build_s = time.perf_counter() - t

        build_s = {'bm25': bm25_build_s, 'faiss_flat': flat_build_s,
                   'faiss_hnsw': hnsw_build_s, 'hybrid_rrf': bm25_build_s + flat_build_s}
        storage_mb = {'bm25': None,
                      'faiss_flat': round(faiss.serialize_index(flat).nbytes / 1e6, 4),
                      'faiss_hnsw': round(faiss.serialize_index(hnsw).nbytes / 1e6, 4),
                      'hybrid_rrf': None}
        # Hybrid retrieval uses the same fixed pool size, and separate query
        # embedding time is NOT included in any method's search latency.
        pool_k = min(30, count)
        measurements = {name: [] for name in build_s}
        recall = []
        for qi, (qid, query) in enumerate(queries):
            qvec = query_vectors[qi:qi+1]
            exact_ids = top_ids_from_faiss(flat, qvec, subset, top_k)
            ann_ids = top_ids_from_faiss(hnsw, qvec, subset, top_k)
            recall.append(overlap_fraction(ann_ids, exact_ids))
            def run_hybrid():
                b = bm25.search(query, pool_k)
                scores, ids = flat.search(qvec, pool_k)
                sem = [(subset[int(i)], float(score))
                       for score, i in zip(scores[0], ids[0]) if int(i) >= 0]
                return reciprocal_rank_fusion({'bm25': b, 'faiss_flat': sem},
                                               rrf_k=60, top_k=top_k)
            methods = {
                'bm25': lambda q=query: bm25.search(q, top_k),
                'faiss_flat': lambda v=qvec: flat.search(v, min(top_k, count)),
                'faiss_hnsw': lambda v=qvec: hnsw.search(v, min(top_k, count)),
                'hybrid_rrf': run_hybrid,
            }
            for method, call in methods.items():
                for _ in range(warmup):
                    call()
                for ri in range(repeats):
                    _, elapsed = _time_one(call)
                    measurements[method].append(elapsed)
                    raw.append({'corpus_size': count, 'method': method,
                                'query_id': qid, 'repeat': ri+1,
                                'retrieval_ms': round(elapsed, 6)})
        for method, durations in measurements.items():
            median, p95 = summary_ms(durations)
            item = {'corpus_size': count, 'method': method,
                    'num_questions': len(queries), 'repeats_per_question': repeats,
                    'build_seconds': round(build_s[method], 4),
                    'median_retrieval_ms': median, 'p95_retrieval_ms': p95,
                    'index_storage_mb': storage_mb[method],
                    'ann_overlap_at_k': round(statistics.mean(recall), 4)
                    if method == 'faiss_hnsw' else None}
            summaries.append(item)
            print(f'  {method:13s} median={median:8.3f} ms  p95={p95:8.3f} ms')

    _write_csv(out_dir / 'retrieval_scaling_raw.csv', raw,
               ['corpus_size', 'method', 'query_id', 'repeat', 'retrieval_ms'])
    _write_csv(out_dir / 'retrieval_scaling_summary.csv', summaries,
               ['corpus_size', 'method', 'num_questions', 'repeats_per_question',
                'build_seconds', 'median_retrieval_ms', 'p95_retrieval_ms',
                'index_storage_mb', 'ann_overlap_at_k'])
    run_manifest = {
        'run_utc': datetime.now(timezone.utc).isoformat(),
        'platform': platform.platform(), 'python': platform.python_version(),
        'dataset_sha256': sha256_file(csv_path),
        'original_index_manifest': manifest,
        'query_set': str(queries_file),
        'n_queries': len(queries), 'corpus_sizes': sizes,
        'repeats': repeats, 'warmup_per_query': warmup, 'top_k': top_k,
        'embedding_model': MODEL_NAME,
        'query_embedding_batch_seconds': round(query_embeddings_s, 4),
        'timing_scope': 'Retrieval only, excludes model loading and query encoding',
        'storage_scope': 'FAISS index only, excludes review metadata and model weights',
        'index_build_scope': 'Uses precomputed review embeddings; excludes their original creation',
        'hnsw_overlap_scope': 'Overlap with exact vector top-k, NOT human relevance recall',
        'subset_policy': 'First N rows of existing seeded reservoir sample; same reviews for all methods',
    }
    (out_dir / 'benchmark_manifest.json').write_text(
        json.dumps(run_manifest, indent=2), encoding='utf-8')
    print('\nSaved benchmark files to:', out_dir)
    print('Summary:', out_dir / 'retrieval_scaling_summary.csv')
    return summaries


def main():
    parser = argparse.ArgumentParser(description='Group 1 retrieval scalability benchmark')
    parser.add_argument('--input', default='data/processed/reviews_10k.csv')
    parser.add_argument('--index-dir', default='data/indexes/all_beauty_10k')
    parser.add_argument('--queries-file', default='docs/evaluation_queries.json')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1000, 3000, 9994])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--out-dir', default='results/scalability_10k')
    args = parser.parse_args()
    run(args.input, args.index_dir, args.queries_file, args.sizes,
        args.repeats, args.warmup, args.top_k, args.out_dir)


if __name__ == '__main__':
    main()
