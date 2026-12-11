"""Unit tests for local privacy-conscious artifact manifests."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.reproducibility_manifest import build_manifest, describe_file, main, sha256_file


class ReproducibilityManifestTests(unittest.TestCase):
    def test_hash_matches_known_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'fixture.txt'
            path.write_bytes(b'abc')
            self.assertEqual(sha256_file(path), hashlib.sha256(b'abc').hexdigest())
            self.assertEqual(describe_file(path, include_hash=True)['bytes'], 3)

    def test_manifest_never_copies_review_text_or_absolute_path(self):
        with tempfile.TemporaryDirectory() as d:
            input_file = Path(d) / 'reviews.csv'
            input_file.write_text('review_text\ncontact me at private@example.test\n')
            index_dir = Path(d) / 'index'
            index_dir.mkdir()
            (index_dir / 'flat.faiss').write_bytes(b'FAISS')
            report = build_manifest(input_file, index_dir)
            rendered = json.dumps(report)
            self.assertNotIn('private@example.test', rendered)
            self.assertNotIn(str(Path(d)), rendered)
            self.assertEqual(report['index_files'][0]['file'], 'flat.faiss')
            self.assertEqual(report['total_index_bytes'], 5)

    def test_missing_files_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                build_manifest(Path(d) / 'missing.csv')

    def test_cli_writes_local_report_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            input_file, output = Path(d) / 'fixture.csv', Path(d) / 'report.json'
            input_file.write_text('review_text\nno irritation\n')
            self.assertEqual(main(['--input', str(input_file), '--output', str(output)]), 0)
            obj = json.loads(output.read_text())
            self.assertEqual(obj['input']['file'], 'fixture.csv')
            with self.assertRaises(SystemExit):
                main(['--input', str(input_file), '--output', str(output)])


if __name__ == '__main__':
    unittest.main()
