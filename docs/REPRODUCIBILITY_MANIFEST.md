# Reproducibility manifest (Kapche's workstream)

This standard-library command records a minimal resource summary for data and locally built indexes. It does **not** export review text, personal IDs or the model's outputs. The result belongs in ignored `results/`, not in public source control.

Run the test independently:

```bash
python -m unittest discover -s tests -p 'test_reproducibility_manifest.py' -v
```

Run a tiny smoke test without the Amazon dataset:

```bash
python -m src.reproducibility_manifest \
  --input tests/fixture_reviews.jsonl \
  --output results/reproducibility/fixture_manifest.json
```

Run the full local check on Kapche's Mac:

```bash
python -m src.reproducibility_manifest \
  --input data/processed/reviews_full.csv \
  --index-dir data/indexes/all_beauty_full \
  --output results/reproducibility/full_manifest.json
```

The optional `--include-hashes` mode computes SHA-256 file hashes and reads large index files; it may be slow. The manifest is useful evidence of file sizes and the runtime environment but does not prove that other computers reproduce identical results.

**Before merging:** Review the code, run the tests, make an improvement you can explain, commit your own work, and request Tesfom's review. Do not claim ownership of code you did not personally develop, test or revise.
