# Phase 7 quality verification (Tesfom's workstream)

This module reviews the outputs of the existing seven-case **synthetic** privacy/robustness experiment. The script classifies likely failures and supported-citation *candidates*. It is not a fairness audit and does not prove cited claims are factually supported.

On Tesfom's computer, run the included unit tests (no Amazon data or Ollama needed):

```bash
python -m unittest discover -s tests -p 'test_robustness_verification.py' -v
```

On a computer with the existing Phase 7 local results, run:

```bash
python -m src.robustness_verification \
  --input results/phase7_robustness/robustness_answers.jsonl \
  --output results/phase7_robustness/quality_triage.json
```

The local output contains only case names and audit labels; no customer review text or model-generated answers. All final quality statements still need human checking against the test evidence.

**Before merging:** Tesfom should examine the rule order, run tests, inspect any false-abstention cases, make at least one substantive improvement, and explain his modifications in a pull request. Kapche reviews and verifies the changes.
