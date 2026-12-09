"""Download the official Amazon Reviews 2023 All_Beauty files."""
import argparse
from pathlib import Path
from urllib.request import Request, urlopen

BASE = 'https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw'
SOURCES = {
    'reviews': (f'{BASE}/review_categories/All_Beauty.jsonl.gz', 'All_Beauty.jsonl.gz'),
    'metadata': (f'{BASE}/meta_categories/meta_All_Beauty.jsonl.gz', 'meta_All_Beauty.jsonl.gz'),
}


def download(kind: str, directory: Path, overwrite: bool = False) -> Path:
    url, filename = SOURCES[kind]
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / filename
    if dst.exists() and not overwrite:
        print(f'Already present: {dst}')
        return dst
    temp = dst.with_suffix(dst.suffix + '.part')
    request = Request(url, headers={'User-Agent': 'Group1-Academic-RAG/1.0'})
    try:
        with urlopen(request, timeout=90) as response, temp.open('wb') as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
        temp.replace(dst)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    print(f'Downloaded {dst} ({dst.stat().st_size:,} bytes)')
    return dst


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=sorted(SOURCES), required=True)
    parser.add_argument('--directory', type=Path, default=Path('data/raw'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    download(args.kind, args.directory, args.overwrite)
