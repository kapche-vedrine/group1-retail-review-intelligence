"""One-person, resumable, blind annotation for Q07-Q12 in a VS Code terminal.

Usage:
  python -m src.annotate_solo
  python -m src.annotate_solo --status

Only the human's own judgments are stored. No automatic labels are generated.
Do not report Cohen's kappa with only one annotator.
"""

import argparse
import csv
import os
from pathlib import Path

COLS = ['query_id', 'category', 'query', 'review_id', 'parent_asin', 'rating',
        'review_text', 'relevance_0_1_2', 'reason_optional']
DEFAULT_IN = Path('results/annotation_holdout/annotator_A.csv')
DEFAULT_OUT = Path('results/annotation_holdout/annotator_A_labeled.csv')


def read_rows(path):
    with Path(path).open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLS:
            raise ValueError(f'Unexpected CSV columns in {path}. Expected {COLS}; got {reader.fieldnames}')
        rows = list(reader)
    if not rows or any(None in r for r in rows):
        raise ValueError('Blank or malformed CSV; check the original annotation export')
    ids = [(r['query_id'], r['review_id']) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate question–review pairs found')
    return rows


def validate_resume(input_rows, output_rows):
    if len(input_rows) != len(output_rows):
        raise ValueError('Annotation pool size changed. Previous labels were not overwritten.')
    for i, (src, dst) in enumerate(zip(input_rows, output_rows), 2):
        for col in COLS[:7]:
            if src[col] != dst[col]:
                raise ValueError(f'Input changed at CSV row {i}, column {col}')
        if dst['relevance_0_1_2'].strip() not in ('', '0', '1', '2'):
            raise ValueError(f'Invalid relevance grade at CSV row {i}')


def safe_save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(temp, path)


def progress(rows):
    completed = sum(r['relevance_0_1_2'].strip() in ('0','1','2') for r in rows)
    return completed, len(rows)


def run(input_path=DEFAULT_IN, output_path=DEFAULT_OUT, status=False):
    if not Path(input_path).is_file():
        raise FileNotFoundError(f'{input_path} missing. First run: python -m src.prepare_holdout')
    source = read_rows(input_path)
    rows = read_rows(output_path) if Path(output_path).exists() else source
    validate_resume(source, rows)
    if status:
        completed, total = progress(rows)
        print(f'Completed {completed}/{total} human annotations. Output: {output_path}')
        return
    while True:
        remaining = [i for i, row in enumerate(rows) if row['relevance_0_1_2'].strip() not in ('0','1','2')]
        if not remaining:
            safe_save(output_path, rows)
            print(f'\nCOMPLETE: {len(rows)}/{len(rows)} labels saved in {output_path}')
            print('Evaluate: python -m src.annotation_pipeline evaluate --labels results/annotation_holdout/annotator_A_labeled.csv --rankings results/annotation_holdout/rankings_private.csv --output-dir results/annotation_holdout/solo_test --k 10')
            return
        ix = remaining[0]
        row = rows[ix]
        completed = len(rows)-len(remaining)
        print('\n' + '='*65)
        print(f'Human label {completed+1}/{len(rows)} | Question {row["query_id"]}')
        print('QUESTION: ' + row['query'].strip())
        print('\nFULL REVIEW:\n' + row['review_text'].strip())
        print('\n0 = no / opposite | 1 = partly relevant | 2 = fully answers')
        print('Type q to save & exit, ? for examples.')
        try:
            choice = input('Your relevance grade > ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = 'q'
        if choice == 'q':
            safe_save(output_path, rows)
            print(f'Saved {completed}/{len(rows)}. Run the same command to resume.')
            return
        if choice == '?':
            print('Example complaint question: "bad odor" = 2 if review states odor is bad;')
            print('1 if odor is mentioned but unclear; 0 if odor is praised or not mentioned.')
            continue
        if choice not in ('0','1','2'):
            print('Enter only 0, 1, 2, q, or ?')
            continue
        rows[ix]['relevance_0_1_2'] = choice
        safe_save(output_path, rows)


def main():
    p = argparse.ArgumentParser(description='Blinded local annotation, Q07–Q12')
    p.add_argument('--input', type=Path, default=DEFAULT_IN)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--status', action='store_true')
    args = p.parse_args()
    run(args.input, args.output, args.status)


if __name__ == '__main__':
    main()
