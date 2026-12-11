"""Collect a privacy-conscious, local reproducibility manifest for Group 1.

This utility does NOT export customer review text or reviewer identifiers.
The manifest is saved under results/, which the project .gitignore excludes.

Example:
    python -m src.reproducibility_manifest \
        --input data/processed/reviews_full.csv \
        --index-dir data/indexes/all_beauty_full \
        --output results/reproducibility/full_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a file checksum without loading the complete file into memory."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def describe_file(path: Path, include_hash: bool = False) -> dict:
    """Report file name and size but never file contents or full local path."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'File does not exist: {path.name}')
    description = {'file': path.name, 'bytes': path.stat().st_size}
    if include_hash:
        description['sha256'] = sha256_file(path)
    return description


def build_manifest(input_path: Path, index_dir: Path | None = None,
                   include_hash: bool = False) -> dict:
    """Create a resource manifest; review data stay on the local computer."""
    input_path = Path(input_path)
    info = {
        'schema_version': 1,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'environment': {
            'python': '.'.join(map(str, sys.version_info[:3])),
            'operating_system': platform.system(),
            'architecture': platform.machine(),
        },
        'input': describe_file(input_path, include_hash=include_hash),
        'index_files': [],
        'limitations': (
            'Metadata and optional hashes document local artifacts. '
            'This tool does not verify model accuracy or reproducibility on another computer.'
        ),
    }
    if index_dir is not None:
        index_dir = Path(index_dir)
        if not index_dir.is_dir():
            raise NotADirectoryError(f'Index directory does not exist: {index_dir.name}')
        for child in sorted(index_dir.iterdir(), key=lambda p: p.name):
            if child.is_file():
                info['index_files'].append(describe_file(child, include_hash=include_hash))
    info['total_index_bytes'] = sum(x['bytes'] for x in info['index_files'])
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Local cleaned CSV or sample fixture')
    parser.add_argument('--index-dir', default=None, help='Optional local FAISS index directory')
    parser.add_argument('--output', default='results/reproducibility/manifest.json')
    parser.add_argument('--include-hashes', action='store_true',
                        help='Compute SHA-256 for each input/index file (more I/O)')
    args = parser.parse_args(argv)

    report = build_manifest(args.input, args.index_dir, args.include_hashes)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error(f'Refusing to overwrite an existing report: {output}')
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Manifest saved to: {output}')
    print(f"Input size: {report['input']['bytes']:,} bytes")
    print(f"Index files: {len(report['index_files'])}")
    print('No customer review text was copied into the manifest.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
