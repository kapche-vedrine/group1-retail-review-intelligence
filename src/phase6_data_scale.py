"""Phase 6A: full Amazon All Beauty ETL and reproducible larger-scale sample.

Uses Group 1's existing prepare._normalise to maintain the same preprocessing,
review ID generation, deduplication and privacy decisions as the 10k baseline.

No sentence embedding, FAISS, LLM or network call occurs in this module.
"""

import argparse
import csv
import json
import platform
import random
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

from src.prepare import FIELDS, prepare
from src.semantic_search import sha256_file


def peak_rss_mb():
    """OS-reported process peak RSS; macOS returns bytes, Linux kilobytes."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == 'Darwin':
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


def check_fresh(output_paths):
    for path in output_paths:
        if Path(path).exists():
            raise FileExistsError(
                f'Existing file would be overwritten: {path}. '
                'Use new output filenames to preserve prior experiments.'
            )


def _atomic_json(target, contents):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.partial')
    try:
        temporary.write_text(json.dumps(contents, indent=2, ensure_ascii=False), encoding='utf-8')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def full_ingestion(source, output, profile_file, manifest_file):
    """Process ALL raw JSONL records without keeping raw review records in RAM."""
    source, output, profile_file, manifest_file = map(
        Path, (source, output, profile_file, manifest_file)
    )
    if not source.is_file():
        raise FileNotFoundError(f'Raw data not found: {source}')
    if len({p.resolve() for p in (source, output, profile_file, manifest_file)}) != 4:
        raise ValueError('Input and output paths must be different')
    check_fresh((output, profile_file, manifest_file))
    output.parent.mkdir(parents=True, exist_ok=True)
    profile_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(output.name + '.partial')
    temporary_profile = profile_file.with_name(profile_file.name + '.partial')
    check_fresh((temporary_output, temporary_profile))

    start = time.perf_counter()
    try:
        profile = prepare(source, temporary_output, temporary_profile)
        # The existing preparer correctly writes CSV incrementally and
        # deduplicates by a SHA-256-derived review ID (no user_id column).
        temporary_output.replace(output)
        profile['output_file'] = str(output)
        _atomic_json(profile_file, profile)
        elapsed = round(time.perf_counter() - start, 3)
        manifest = {
            'phase': '6A_full_data_ingestion',
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_file': str(source),
            'source_sha256': sha256_file(source),
            'raw_bytes': source.stat().st_size,
            'cleaned_csv_file': str(output),
            'cleaned_csv_sha256': sha256_file(output),
            'cleaned_csv_bytes': output.stat().st_size,
            'counts': profile['counts'],
            'cleaning_seconds': elapsed,
            'peak_process_rss_mb': peak_rss_mb(),
            'python_version': platform.python_version(),
            'platform': platform.platform(),
            'method': 'existing src.prepare.prepare; streaming raw JSONL and exact dedup',
            'limitations': (
                'Cleaning time excludes subsequent SHA-256 checksum calculation. '
                'Peak RSS is process high-water mark, not average RAM. '
                'Input sizes are raw file bytes, not in-memory size.'
            ),
        }
        _atomic_json(manifest_file, manifest)
        print('\nFULL DATASET INGESTION COMPLETE')
        print(f"Raw records: {profile['counts'].get('sampled_raw_records', 0):,}")
        print(f"Cleaned unique reviews: {profile['counts'].get('cleaned_reviews', 0):,}")
        print(f"Cleaning wall time: {elapsed:.3f} s")
        print(f"Peak process RSS: {manifest['peak_process_rss_mb']} MB")
        print(f'Manifest: {manifest_file}')
        print(f'Cleaned CSV: {output}')
        return manifest
    finally:
        temporary_output.unlink(missing_ok=True)
        temporary_profile.unlink(missing_ok=True)


def reservoir_sample_csv(input_csv, output_csv, sample_size, seed=42):
    """Uniform random sample of cleaned rows; deterministic randomized order.

    Reservoir sampling uses O(sample_size) rows of RAM instead of reading the
    complete cleaned dataset into a Python list. Shuffling the final sample
    makes first-N benchmark subsets nested without introducing original-order
    (e.g. temporal) bias into smaller N values.
    """
    if sample_size < 1:
        raise ValueError('sample_size must be >= 1')
    source, target = Path(input_csv), Path(output_csv)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.resolve() == target.resolve():
        raise ValueError('Sample cannot overwrite source CSV')
    check_fresh((target, target.with_name(target.name + '.partial')))
    # Very long user-written reviews may exceed Python CSV's default 128 KiB field cap.
    csv.field_size_limit(2**30)
    rng = random.Random(seed)
    selected = []
    count = 0
    with source.open('r', newline='', encoding='utf-8') as input_handle:
        reader = csv.DictReader(input_handle)
        columns = list(reader.fieldnames or [])
        if not set(FIELDS).issubset(set(columns)):
            raise ValueError('Full cleaned CSV must contain the existing Phase 1 field names')
        if 'user_id' in columns:
            raise ValueError('Refusing to export an unredacted user_id column')
        for count, row in enumerate(reader, 1):
            if count <= sample_size:
                selected.append(row)
            else:
                pos = rng.randrange(count)
                if pos < sample_size:
                    selected[pos] = row
    if count < sample_size:
        raise ValueError(f'Only {count} rows available; requested {sample_size}')
    random.Random(seed + 1).shuffle(selected)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.partial')
    try:
        with partial.open('w', newline='', encoding='utf-8') as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(selected)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return count


def sample_for_scaling(input_csv, sample_size, output_csv, manifest_file, seed=42):
    input_csv, output_csv, manifest_file = map(Path, (input_csv, output_csv, manifest_file))
    check_fresh((output_csv, manifest_file))
    start = time.perf_counter()
    population = reservoir_sample_csv(input_csv, output_csv, sample_size, seed)
    elapsed = round(time.perf_counter() - start, 3)
    manifest = {
        'phase': '6A_scalability_sample',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'full_cleaned_file': str(input_csv),
        'full_cleaned_sha256': sha256_file(input_csv),
        'total_cleaned_reviews': population,
        'sample_size': sample_size,
        'seed': seed,
        'shuffle_seed': seed + 1,
        'method': 'reservoir sample without replacement, then deterministic shuffle',
        'sample_csv_file': str(output_csv),
        'sample_csv_sha256': sha256_file(output_csv),
        'sample_csv_bytes': output_csv.stat().st_size,
        'sampling_seconds': elapsed,
        'peak_process_rss_mb': peak_rss_mb(),
        'purpose': 'New larger-scale benchmark; DOES NOT replace the 10k human-labeled dataset',
        'limitations': (
            'Sample is a separate seeded draw from the full cleaned corpus and is not '
            'the same as the earlier 10k development sample. '
            'Smaller benchmark sizes are nested first-N subsets of shuffled sample.'
        ),
    }
    _atomic_json(manifest_file, manifest)
    print('\nLARGE-SCALE SAMPLE COMPLETE')
    print(f'Population: {population:,} cleaned reviews')
    print(f'Random sample: {sample_size:,} reviews')
    print(f'Sampling time: {elapsed:.3f} s')
    print(f'Sampled CSV: {output_csv}')
    print(f'Manifest: {manifest_file}')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description='Group 1 Phase 6A: full data + 50k/100k scaling sample')
    sub = parser.add_subparsers(dest='command', required=True)
    full = sub.add_parser('prepare-full', help='Clean every raw record to a full-size CSV')
    full.add_argument('--input', default='data/raw/All_Beauty.jsonl')
    full.add_argument('--output', default='data/processed/reviews_full.csv')
    full.add_argument('--profile', default='results/scalability_large/full_profile.json')
    full.add_argument('--manifest', default='results/scalability_large/full_ingestion_manifest.json')
    sample = sub.add_parser('sample', help='Select a random, reproducible benchmark sample')
    sample.add_argument('--input', default='data/processed/reviews_full.csv')
    sample.add_argument('--size', type=int, default=50000)
    sample.add_argument('--output', default='data/processed/reviews_50k.csv')
    sample.add_argument('--manifest', default='results/scalability_large/sample_50k_manifest.json')
    sample.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.command == 'prepare-full':
        full_ingestion(args.input, args.output, args.profile, args.manifest)
    else:
        sample_for_scaling(args.input, args.size, args.output, args.manifest, args.seed)


if __name__ == '__main__':
    main()
