"""Basic exploratory dataset statistics without third-party dependencies."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def summarize(path):
    ratings, products = Counter(), Counter()
    total, verified, missing_title = 0, 0, 0
    with Path(path).open(newline='', encoding='utf-8') as source:
        for row in csv.DictReader(source):
            total += 1
            ratings[row['rating']] += 1
            products[row['parent_asin']] += 1
            verified += row['verified_purchase'] == 'True'
            missing_title += not row['title'].strip()
    print('Clean reviews:', total)
    print('Unique products:', len(products))
    print('Verified purchases:', verified)
    print('Missing titles:', missing_title)
    print('Rating distribution:', dict(sorted(ratings.items())))
    print('Top 5 reviewed products:', products.most_common(5))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    summarize(p.parse_args().input)
