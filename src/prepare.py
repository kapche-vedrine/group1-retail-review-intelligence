"""Stream-clean Amazon review JSON Lines, optionally reservoir-sample records."""
import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

FIELDS = ['review_id', 'parent_asin', 'rating', 'title', 'text', 'review_text',
          'timestamp_ms', 'verified_purchase', 'helpful_vote']


@contextmanager
def open_text(path):
    with (gzip.open(path, 'rt', encoding='utf-8') if str(path).endswith('.gz')
          else open(path, 'r', encoding='utf-8')) as f:
        yield f


def read_raw(path):
    with open_text(path) as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def reservoir(records, n, seed):
    rng = random.Random(seed)
    selected = []
    for index, record in enumerate(records):
        if index < n:
            selected.append(record)
        else:
            position = rng.randint(0, index)
            if position < n:
                selected[position] = record
    return selected


def _normalise(record):
    title = str(record.get('title') or '').strip()
    body = str(record.get('text') or '').strip()
    asin = str(record.get('parent_asin') or '').strip()
    if not body:
        return None, 'missing_review_body'
    try:
        rating = float(record.get('rating'))
    except (TypeError, ValueError):
        return None, 'invalid_rating'
    if not 1 <= rating <= 5:
        return None, 'invalid_rating'
    if not asin:
        return None, 'missing_parent_asin'
    try:
        timestamp = int(record.get('timestamp'))
    except (TypeError, ValueError):
        return None, 'invalid_timestamp'
    # Hash precise source attributes; do not publish reviewer identifier.
    signature = json.dumps([
        str(record.get('user_id') or ''), asin, timestamp, title, body, rating
    ], ensure_ascii=False, separators=(',', ':'))
    review_id = hashlib.sha256(signature.encode('utf-8')).hexdigest()[:24]
    try:
        helpful_vote = max(0, int(record.get('helpful_vote') or 0))
    except (TypeError, ValueError):
        helpful_vote = 0
    verified = record.get('verified_purchase')
    return {
        'review_id': review_id, 'parent_asin': asin, 'rating': rating,
        'title': title, 'text': body, 'review_text': (title + '\n' + body).strip(),
        'timestamp_ms': timestamp, 'verified_purchase': verified if isinstance(verified, bool) else '',
        'helpful_vote': helpful_vote,
    }, None


def prepare(source, destination, profile_path, sample_size=None, seed=42):
    if sample_size is not None and sample_size <= 0:
        raise ValueError('--sample-size must be positive')
    source, destination, profile_path = map(Path, (source, destination, profile_path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    records = reservoir(read_raw(source), sample_size, seed) if sample_size else read_raw(source)
    counts = Counter()
    ratings = Counter()
    seen = set()
    with destination.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for record in records:
            counts['sampled_raw_records'] += 1
            row, reason = _normalise(record)
            if reason:
                counts[reason] += 1
                continue
            if row['review_id'] in seen:
                counts['duplicate_exact_source'] += 1
                continue
            seen.add(row['review_id'])
            writer.writerow(row)
            counts['cleaned_reviews'] += 1
            ratings[str(row['rating'])] += 1
    profile = {
        'source_file': str(source), 'output_file': str(destination),
        'sampling_method': 'reservoir_sampling_raw_records' if sample_size else 'full_stream',
        'sample_size_requested': sample_size, 'seed': seed,
        'counts': dict(counts), 'rating_distribution': dict(sorted(ratings.items()))
    }
    profile_path.write_text(json.dumps(profile, indent=2), encoding='utf-8')
    print(json.dumps(profile, indent=2))
    return profile


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--sample-size', type=int)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    prepare(a.input, a.output, a.profile, a.sample_size, a.seed)
