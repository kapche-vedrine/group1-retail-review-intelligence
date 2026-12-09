"""Prepare blind Q07-Q12 human annotation pool without overwriting existing labels.

Usage from group1_retail_rag root:
  python -m src.prepare_holdout

This intentionally refuses to overwrite results/annotation_holdout once created.
"""

import argparse
from pathlib import Path
from src.annotation_pipeline import prepare


def holdout_preflight(output_dir, queries_file):
    out = Path(output_dir)
    qfile = Path(queries_file)
    if not qfile.is_file():
        raise FileNotFoundError(f'Missing held-out query file: {qfile}')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f'{out} is not empty. Refusing to overwrite previous annotations. '
            'If you already prepared Q07-Q12, run: python -m src.annotate_solo'
        )


def main():
    p = argparse.ArgumentParser(description='Safely prepare Q07-Q12 test queries for human annotation')
    p.add_argument('--input', default='data/processed/reviews_10k.csv')
    p.add_argument('--index-dir', default='data/indexes/all_beauty_10k')
    p.add_argument('--queries', default='docs/evaluation_queries_Q07_Q12.json')
    p.add_argument('--output-dir', default='results/annotation_holdout')
    args = p.parse_args()
    holdout_preflight(args.output_dir, args.queries)
    prepare(index_dir=args.index_dir, input_csv=args.input,
            queries_file=args.queries, output_dir=args.output_dir,
            top_k=10, pool_k=30, limit_queries=0, seed=42)
    print('\nNext: python -m src.annotate_solo')


if __name__ == '__main__':
    main()
