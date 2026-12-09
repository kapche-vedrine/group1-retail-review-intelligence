"""Group 1 Phase 5B — reproducible RAG LLM quantization benchmark.

Measures Q4 vs Q8 Phi-3 Mini on IDENTICAL question + review evidence.
The model's RAW response is measured, not the rule-based fallback that our
Streamlit app may apply. No fabricated answer-quality scores are produced.
Uses only the Python standard library plus the project's existing code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen

OLLAMA_ROOT = 'http://127.0.0.1:11434'
MODELS = (
    'phi3:3.8b-mini-4k-instruct-q4_0',
    'phi3:3.8b-mini-4k-instruct-q8_0',
)


def load_questions(path):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, list) or not raw:
        raise ValueError('Questions file must contain a nonempty JSON list')
    out = []
    seen = set()
    for item in raw:
        qid, question = item.get('query_id'), item.get('query')
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError('query_id must be unique and nonblank')
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must be a nonblank string')
        seen.add(qid)
        out.append({'query_id': qid, 'query': question,
                    'task_type': item.get('task_type', 'unknown'),
                    'expected_behavior': item.get('expected_behavior', '')})
    return out


def ns_to_ms(number):
    """Ollama response durations are nanoseconds. Missing values stay missing."""
    return round(number / 1e6, 3) if isinstance(number, (int, float)) and number >= 0 else None


def is_abstention(text):
    s = str(text or '').casefold()
    return any(snip in s for snip in (
        'insufficient evidence', 'cannot determine', 'not enough information',
        'cannot calculate', 'do not provide enough', 'does not provide',
        'do not provide sufficient evidence',
    ))


def citation_analysis(answer, evidence_ids):
    from re import findall
    found = sorted(set(findall(r'\[([a-f0-9]{24})\]', answer or '')))
    valid = set(evidence_ids)
    return {'cited_ids': found, 'unknown_citations': sorted(set(found) - valid),
            'has_citations': bool(found)}


def _get(url, timeout=30):
    with urlopen(url, timeout=timeout) as response:
        return json.load(response)


def ollama_models(root=OLLAMA_ROOT):
    raw = _get(root + '/api/tags')
    return {entry['name']: entry for entry in raw.get('models', [])}


def ollama_chat(messages, model, root=OLLAMA_ROOT, timeout=240, num_predict=250):
    data = json.dumps({
        'model': model, 'messages': messages, 'stream': False,
        'keep_alive': '5m',
        'options': {'temperature': 0, 'seed': 42,
                    'num_ctx': 4096, 'num_predict': num_predict},
    }).encode('utf-8')
    request = Request(root + '/api/chat', data=data,
                      headers={'Content-Type': 'application/json'}, method='POST')
    start = time.perf_counter()
    with urlopen(request, timeout=timeout) as response:
        obj = json.load(response)
    wall_ms = round((time.perf_counter() - start) * 1000, 3)
    answer = obj.get('message', {}).get('content', '').strip()
    if not answer:
        raise ValueError('Ollama returned an empty answer for ' + model)
    counts = obj.get('eval_count')
    eval_ns = obj.get('eval_duration')
    tokens_per_s = (counts * 1e9 / eval_ns) if isinstance(counts, int) and isinstance(eval_ns, (int, float)) and eval_ns > 0 else None
    return {
        'answer': answer, 'wall_ms': wall_ms,
        'ollama_total_ms': ns_to_ms(obj.get('total_duration')),
        'model_load_ms': ns_to_ms(obj.get('load_duration')),
        'prompt_eval_ms': ns_to_ms(obj.get('prompt_eval_duration')),
        'generation_ms': ns_to_ms(obj.get('eval_duration')),
        'prompt_tokens': obj.get('prompt_eval_count'),
        'generated_tokens': counts,
        'generation_tokens_per_second': round(tokens_per_s, 3) if tokens_per_s is not None else None,
    }


def summarise(records):
    if not records:
        raise ValueError('Expected at least one benchmark result')
    grouped = {}
    for r in records:
        grouped.setdefault(r['model'], []).append(r)
    results = []
    for model, subset in grouped.items():
        def med(key):
            numbers = [r[key] for r in subset if r.get(key) is not None]
            return round(statistics.median(numbers), 3) if numbers else None
        results.append({
            'model': model, 'runs': len(subset),
            'median_wall_ms': med('wall_ms'),
            'median_model_load_ms': med('model_load_ms'),
            'median_generation_ms': med('generation_ms'),
            'median_tokens_per_second': med('generation_tokens_per_second'),
            'abstention_rate': round(sum(bool(r['abstained']) for r in subset) / len(subset), 4),
            'uncited_answer_rate': round(sum(not r['has_citations'] for r in subset) / len(subset), 4),
            'invalid_citation_rate': round(sum(bool(r['unknown_citations']) for r in subset) / len(subset), 4),
        })
    return results


def save_csv(path, rows, columns):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'unknown_citations': '|'.join(row['unknown_citations'])}
                            if isinstance(row.get('unknown_citations'), list) else row)


def run(questions_file, csv_path, index_dir, output_dir, models, repeats,
        warmups, top_k, pool_k, root, num_predict):
    if repeats < 1 or warmups < 0 or top_k < 1 or pool_k < top_k:
        raise ValueError('repeats >=1, warmups >=0, 1<=top_k<=pool_k required')
    if not models or len(set(models)) != len(models):
        raise ValueError('Provide distinct model names')
    questions = load_questions(questions_file)
    # Delayed import prevents PyTorch/FAISS import-order crash on Apple Silicon.
    from src.review_rag import build_messages
    from src.review_rag import create_retriever
    from src.semantic_search import sha256_file
    try:
        available = ollama_models(root)
    except (URLError, HTTPError, TimeoutError) as exc:
        raise RuntimeError('Cannot reach Ollama. Run: brew services start ollama') from exc
    missing = [m for m in models if m not in available]
    if missing:
        raise RuntimeError('Install missing Ollama models first: ' + ', '.join('ollama pull ' + m for m in missing))
    print('Loading one common retrieval system for all models...')
    retriever = create_retriever(str(csv_path), str(index_dir))
    print(f'Preparing identical evidence for {len(questions)} questions...')
    cases = []
    for item in questions:
        search = retriever.search(item['query'], top_k=top_k, pool_k=pool_k)
        messages, evidence = build_messages(item['query'], search['hybrid'])
        cases.append({**item, 'messages': messages, 'evidence': evidence,
                      'evidence_ids': [e['review_id'] for e in evidence],
                      'evidence_sha256': hashlib.sha256(json.dumps(
                          messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()})
    raw = []
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Sequential models reduce RAM pressure. Warmups are untimed and excluded.
    for model in models:
        print(f'\nTesting {model} ...')
        for i in range(warmups):
            ollama_chat(cases[i % len(cases)]['messages'], model,
                        root=root, num_predict=num_predict)
        for case in cases:
            for i in range(repeats):
                measured = ollama_chat(case['messages'], model,
                                       root=root, num_predict=num_predict)
                citations = citation_analysis(measured['answer'], case['evidence_ids'])
                entry = {
                    'model': model, 'query_id': case['query_id'],
                    'task_type': case['task_type'], 'repeat': i + 1,
                    'evidence_sha256': case['evidence_sha256'],
                    'abstained': is_abstention(measured['answer']),
                    'has_citations': citations['has_citations'],
                    'unknown_citations': citations['unknown_citations'],
                    **{k: v for k, v in measured.items() if k != 'answer'},
                }
                raw.append(entry)
                with (out / 'model_answers.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps({**entry, 'query': case['query'],
                                        'answer': measured['answer'],
                                        'evidence_ids': case['evidence_ids']}, ensure_ascii=False) + '\n')
                print(f"  {case['query_id']} trial {i+1}: {measured['wall_ms']:.0f} ms; "
                      f"{measured.get('generation_tokens_per_second') or 0:.1f} tok/s")
    columns = ['model','query_id','task_type','repeat','evidence_sha256',
               'wall_ms','ollama_total_ms','model_load_ms','prompt_eval_ms','generation_ms',
               'prompt_tokens','generated_tokens','generation_tokens_per_second',
               'abstained','has_citations','unknown_citations']
    save_csv(out / 'quantization_raw.csv', raw, columns)
    rows = summarise(raw)
    save_csv(out / 'quantization_summary.csv', rows, list(rows[0].keys()))
    metadata = {m: {'download_size_gb': round(available[m].get('size', 0)/1e9, 3),
                    'digest': available[m].get('digest', ''),
                    'quantization': available[m].get('details', {}).get('quantization_level', '')}
                for m in models}
    manifest = {
        'run_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'platform': platform.platform(),
        'dataset_sha256': sha256_file(Path(csv_path)),
        'queries_file': str(questions_file), 'query_count': len(questions),
        'models': models, 'model_metadata': metadata,
        'repeats_per_question': repeats, 'warmups_per_model': warmups,
        'num_predict': num_predict, 'temperature': 0, 'seed': 42,
        'top_k': top_k, 'pool_k': pool_k,
        'methodology': 'Identical evidence per query; model-specific original raw answers, not Streamlit fallback',
        'timing_note': 'wall_ms is end-to-end Ollama chat call only; retriever load and retrieval excluded',
        'quality_note': 'Citation-format and abstention detection are not proof of answer factuality',
    }
    (out / 'benchmark_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('\nSaved:', out / 'quantization_summary.csv')
    print('Note: quality still needs human review. See model_answers.jsonl.')
    for row in rows:
        print(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--questions', default='docs/rag_eval_questions.json')
    ap.add_argument('--input', default='data/processed/reviews_10k.csv')
    ap.add_argument('--index-dir', default='data/indexes/all_beauty_10k')
    ap.add_argument('--output-dir', default='results/quantization')
    ap.add_argument('--models', nargs='+', default=list(MODELS))
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--warmups', type=int, default=1)
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--pool-k', type=int, default=30)
    ap.add_argument('--num-predict', type=int, default=250)
    ap.add_argument('--ollama-root', default=OLLAMA_ROOT)
    args = ap.parse_args()
    run(args.questions, args.input, args.index_dir, args.output_dir,
        args.models, args.repeats, args.warmups, args.top_k,
        args.pool_k, args.ollama_root, args.num_predict)


if __name__ == '__main__':
    main()
