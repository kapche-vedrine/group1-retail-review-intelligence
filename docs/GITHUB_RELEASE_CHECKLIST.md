# Phase 8 — GitHub release and reproducibility checklist

This file helps Group 1 publish the actual project code safely. It is not an assertion that the repository has already been published.

## Before the first commit

1. **Back up the current README** (`cp README.md ../group1_README_before_phase8.md`). The new README replaces the outdated early-milestone document.
2. Keep the existing `.gitignore`; confirm it excludes `data/`, `models/`, `results/`, `.venv/`, `.env`, keys, and generated outputs. Do **not** force-add ignored files.
3. Keep the genuinely small `tests/fixture_reviews.jsonl` used by automated tests; inspect it for real identifiers before publishing.
4. Scan staged files for accidental review data, hard-coded credentials, or personal identifiers, including `reports/*.md` and `docs/`. Do not assume that `.gitignore` catches text pasted into source or Markdown.
5. Preserve raw local results outside Git. Only sanitized aggregates and review-safe analysis should be published.
6. Correct any trailing whitespace reported by `git diff --cached --check`, restage, and rerun the test suite.

## Useful local commands

Run in the existing project folder, with the Python virtual environment active:

```bash
python -m unittest discover -s tests -v

git status --short --untracked-files=all
git diff --cached --check
git diff --cached --stat

git diff --cached --name-only
```

Inspect staged files by name. Check that no staged path begins with `data/`, `models/`, or `results/` and that no secrets are present. A file being ignored today does **not** erase it from history if it was previously committed (the user's current repo appears newly initialized).

Check for tracked paths matching forbidden locations:

```bash
git ls-files --cached | grep -E '^(data/|models/|results/|\.venv/)|(^|/)\.env($|\.)' || true
```

A blank result is expected **for those paths only**. A privacy review of the remaining files is still essential.

**Review source and documents manually.** For example, an email address in a public dataset reference or an explicitly fictional canary is different from real personal information. Automated patterns are not a complete privacy audit.

## Capture environment and evidence

Keep these measurements locally or publish only checked, sanitized version numbers:

```bash
python --version
python -m pip freeze > requirements-lock-local.txt
ollama --version
ollama list
uname -m
```

`requirements-lock-local.txt` can be used to record the exact tested Python environment, but **review it before committing**, and do not claim that the existing `requirements*.txt` pin every dependency. Record operating system, CPU/RAM, dates, seeds, dataset checksum, model tags, repeats, and whether retrieval/LLM loading was included in timings.

For the final report, distinguish these evaluation categories:

- **Raw ingestion / FAISS build times:** full data measured independently.
- **Index-only search latency:** excludes query encoding, LLM and startup.
- **Overlap@k:** HNSW versus exact FAISS, not gold-label relevance.
- **Reranker pilot:** small query set; the Q07–Q12 label provenance still requires verification.
- **Quantization:** same five queries and evidence per model; small sample; no power/energy measurement.
- **Robustness:** seven fixed, synthetic cases; five correct tasks, two false abstentions.
- **Privacy:** regex-pattern rows, not validated personally identifiable information.

## Make the first commit — only after reviewing staged content

```bash
git add README.md docs/GITHUB_RELEASE_CHECKLIST.md
# Review the entire staged file list and its sensitive content.
git diff --cached --check
git status --short
git commit -m "Document reproducible retail review RAG research project"
```

If Git requests your identity, configure it using your preferred public GitHub attribution. Do not copy someone else's identity into `git config`.

## Publish to GitHub — after the local content review

1. Sign in to GitHub and create a **new empty repository** (do not pre-create a README or license if the local project already has a README).
2. Copy the real repository HTTPS URL from GitHub; **do not substitute an example or placeholder URL**.
3. In the local terminal:

```bash
git remote add origin YOUR_ACTUAL_REPOSITORY_URL
git push -u origin main
```

If `origin` already exists, inspect it with `git remote -v` instead of adding it twice. Authenticate using GitHub's supported login/credential process; never paste tokens into source code or commit messages.

4. Add the instructor-designated collaborator through repository **Settings → Collaborators** (menu wording may vary). Confirm the GitHub account identity and use the exact invitation details specified in the assignment; the email address from the course handout might not be associated with an accessible GitHub user.
5. Verify the web repository contains all source modules, tests, and docs—but no full review CSVs, embeddings, index files, secrets, or unexpected raw model outputs.
6. Add the actual repository URL to the README and academic submission.

## Delivery completeness

- [ ] Every command shown in the README is accurate on a clean environment.
- [ ] Clear environment/install instructions and successful unit-test log.
- [ ] Download script and dataset citation; note data terms/privacy.
- [ ] Training and inference commands; pretrained model and quantized tags recorded.
- [ ] Aggregate results for preprocessing, retrieval quality, full-corpus scaling, quantization, and robustness.
- [ ] Methods and limitations disclosed; false abstentions and negative findings retained.
- [ ] Final report, architecture visual, labeled experimental charts, and presentation prepared.
- [ ] Actual GitHub URL and teacher collaborator invitation verified.
