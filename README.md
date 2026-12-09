# Retail Review Intelligence

**Group 1 — Big Data Project | University of Luxembourg**
**Scalable, evidence-based Retrieval-Augmented Generation (RAG) for Amazon customer reviews**

Retail Review Intelligence is a local research prototype that investigates how to retrieve and summarize customer feedback while measuring retrieval quality, scalability, inference efficiency, and robustness. It uses the **Amazon Reviews 2023 / All_Beauty** dataset. The central objective is not merely to build a chatbot, but to **measure what works, what fails, and why**.

> **Project status (December 2026):** Full-corpus preprocessing and indexing completed; BM25/FAISS/hybrid retrieval, a local Phi-3 Mini RAG demo, pilot reranker fine-tuning, evaluation, quantization comparison, and controlled robustness experiments implemented. Research results are exploratory; this is **not** a production safety or product-recommendation system.

## At a glance

| Item | Implementation / observed result |
| --- | --- |
| Data | 701,528 raw All_Beauty review records; **693,547 cleaned, unique reviews** |
| Development corpus | 9,994 cleaned reviews from a seeded 10,000-record raw sample |
| Larger benchmark corpus | 50,000 sampled reviews and the full 693,547-review corpus |
| Keyword retrieval | BM25 (Best Matching 25) |
| Semantic retrieval | `sentence-transformers/all-MiniLM-L6-v2`, 384-dimensional embeddings, FAISS Exact and HNSW |
| Hybrid retrieval | Reciprocal Rank Fusion (RRF) of BM25 and FAISS rankings |
| Neural reranking | Pretrained cross-encoder and small pilot fine-tuning experiment |
| Answer generation | Phi-3 Mini served **locally** via Ollama; review-ID citations |
| Interface | Streamlit (`localhost:8501`) and a command-line interface |
| Experiments | Human relevance pilot; retrieval scaling; 4-bit vs 8-bit model comparison; privacy and robustness probes |
| Automated tests | **67 passing tests** in the last recorded Group 1 run (rerun to verify on another machine) |

## Research questions

1. How do BM25, FAISS Exact, FAISS HNSW, and hybrid RRF compare in search performance as the corpus grows?
2. Do semantic retrieval and neural reranking improve relevance relative to keyword retrieval on a labeled query set?
3. What latency and answer-quality trade-offs arise from running 4-bit versus 8-bit Phi-3 Mini locally?
4. Can a grounded review assistant distinguish positive from negative evidence, resist review-embedded instructions, and abstain appropriately when information is unavailable?
5. What privacy and reproducibility risks arise from working with large collections of user-generated text?

## Architecture

```mermaid
flowchart LR
    A[Amazon All_Beauty JSONL] --> B[Stream, clean, deduplicate]
    B --> C[Cleaned review CSV]
    C --> D[BM25 index]
    C --> E[MiniLM embeddings]
    E --> F[FAISS Exact / HNSW]
    D --> G[RRF hybrid retrieval]
    F --> G
    G --> H[Top review evidence + IDs]
    H --> I[Phi-3 Mini via local Ollama]
    I --> J[Evidence-aware output checks]
    J --> K[Streamlit / CLI answer]
    C --> L[Human relevance and reranker evaluation]
    G --> M[Latency and scaling benchmarks]
    I --> N[Quantization / robustness tests]
```

The **Streamlit demo defaults to the 10k development corpus**; the full-corpus index was built and benchmarked separately. Building a full-corpus index does not automatically switch the demo to that corpus.

## Requirements

- **Python 3.11** recommended (the environment used for these experiments); macOS Apple Silicon was the measured platform.
- Sufficient disk space and memory for the chosen corpus/model. A 16 GiB Mac completed the full embedding build, but hardware requirements vary.
- Internet access for the initial dataset, embedding model, reranker and Ollama downloads.
- **Ollama** installed and running for Phi-3 Mini generation. No cloud LLM API key is needed.

Create a virtual environment and install the dependencies used across the phases:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-phase2.txt
python -m pip install -r requirements-phase3.txt
python -m pip install -r requirements-phase4.txt
python -m unittest discover -s tests -v
```

`requirements.txt` covers the standard-library foundation; additional ML and interface packages are in the phase-specific requirement files. These files specify ranges rather than a fully reproducible lock. See [the release checklist](docs/GITHUB_RELEASE_CHECKLIST.md) for recording exact environment versions before submission. The full inference stack is not supported on every Python/OS configuration.

### macOS stability settings

The Apple Silicon experiments used the following environment settings to avoid thread-library conflicts with PyTorch/FAISS. Prefix the ML commands below with them when reproducing the measured setup:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
```

## Dataset preparation

The implemented downloader retrieves **uncompressed JSONL** from the McAuley Lab's Hugging Face mirror (not the older `.jsonl.gz` links in some early project notes):

```bash
python -m src.download --kind reviews
# Optional product metadata download; the main pipeline does not require this:
# python -m src.download --kind metadata
```

Source: [McAuley Lab — Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). Review the source's terms and redistribution conditions before sharing datasets.

### Development sample

```bash
python -m src.prepare \
  --input data/raw/All_Beauty.jsonl \
  --sample-size 10000 --seed 42 \
  --output data/processed/reviews_10k.csv \
  --profile results/reviews_10k_profile.json
```

Sampling is reproducible and is performed **before cleaning**; therefore 10,000 selected raw records produced **9,994** usable reviews in the recorded run.

### Complete corpus and 50k sample

```bash
python -m src.phase6_data_scale prepare-full
python -m src.phase6_data_scale sample
```

Recorded processing results: 701,528 raw records → 693,547 cleaned unique reviews; 7,261 exact duplicate records and 720 missing-body records removed. Full cleaning took **6.736 seconds**, with **137.83 MB** peak process RSS in that run. The separate 50k sampling operation took **2.701 seconds**. The full-ingestion and sample commands **refuse to overwrite existing outputs**; use new output paths for a rerun.

The preparation pipeline retains stable hashed review IDs and excludes direct reviewer-identifier columns from the exported CSV. **Review text itself is not automatically de-identified** and may still contain personal information.

## Retrieval and indexes

### Build the 10k development indexes

```bash
python -m src.semantic_search build \
  --input data/processed/reviews_10k.csv \
  --index-dir data/indexes/all_beauty_10k \
  --batch-size 8
```

To explore a query without starting an LLM:

```bash
python -m src.hybrid_search \
  --query 'lotion caused a painful rash' \
  --top-k 5 --pool-k 30
```

For larger corpora, replace the input/index paths with `reviews_50k.csv` and `all_beauty_50k`, or `reviews_full.csv` and `all_beauty_full`. The FAISS build command records embedding and index construction times, while `src.benchmark_scaling` compares retrieval approaches on fixed queries.

```bash
python -m src.benchmark_scaling \
  --input data/processed/reviews_full.csv \
  --index-dir data/indexes/all_beauty_full \
  --sizes 100000 300000 693547 \
  --repeats 3 --warmup 1 \
  --out-dir results/scalability_full
```

### Full-corpus measurements

**FAISS build, 693,547 reviews:** 384-dimensional embeddings; **1,760.79 s** encoding, **169.23 s** index construction, **1,946.19 s** overall build (approximately 32 min 26 s).

**Median search latency (milliseconds; lower is better):**

| Retrieval method | 100,000 | 300,000 | 693,547 |
| --- | ---: | ---: | ---: |
| BM25 | 41.040 | 141.558 | 349.766 |
| FAISS Exact | 2.283 | 6.896 | 15.656 |
| FAISS HNSW | **0.042** | **0.047** | **0.051** |
| Hybrid RRF | 43.947 | 146.629 | 363.241 |

**HNSW agreement with exact FAISS:**

| Corpus size | Overlap@k with exact search | HNSW index storage | HNSW construction |
| --- | ---: | ---: | ---: |
| 100,000 | 99.17% | 180.82 MB | 14.58 s |
| 300,000 | 97.50% | 542.44 MB | 60.32 s |
| 693,547 | 99.17% | 1,254.02 MB | 159.50 s |

At full scale, HNSW's **0.051 ms** lookup was approximately **307× faster** than exact FAISS's **15.656 ms** lookup *for this benchmark*. These figures exclude query encoding, model loading, and LLM generation. HNSW overlap is **agreement with exact search**, not a human relevance or recall score. BM25 and hybrid timing include different work from an FAISS index-only lookup, so their ratios should not be presented as end-to-end speedups.

The full-corpus benchmark used **three repeated trials**, and all results were measured locally on one machine; performance may differ on other hardware or query sets.

## Grounded local RAG demo

Install/start Ollama and download the local model:

```bash
# On macOS with Homebrew:
brew install ollama
brew services start ollama
ollama pull phi3:mini
ollama list
```

Ask a question through the terminal:

```bash
python -m src.rag_cli \
  --query 'Which reviews report a rash after using a beauty product?' \
  --top-k 5
```

Or launch the local web interface:

```bash
python -m streamlit run src/rag_app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). The demo retrieves review excerpts, asks Phi-3 Mini to answer only from those excerpts, and displays review IDs and retrieved evidence. The system checks whether cited IDs are among retrieved reviews; **ID validation does not establish factual support**.

A limited rule-based **negation evidence fallback** recovers explicit statements such as “does not irritate my skin” when the LLM incorrectly abstains. The UI distinguishes the fallback from the original LLM answer. It is not evidence that the underlying LLM was retrained or became better at negation.

## Evaluation and research findings

### Human relevance and reranker pilot

The project includes relevance-grading guidelines, a small held-out query set, a pretrained cross-encoder and a fine-tuning script:

```bash
python -m src.annotation_pipeline prepare --limit-queries 6 --top-k 10 --pool-k 30
# Human scoring is required before evaluation; do not substitute invented labels.
python -m src.train_reranker --epochs 1
python -m src.evaluate_reranker
```

A pilot on Q01–Q06 used one annotator; **no genuine inter-annotator reliability statistic can be claimed for that pilot**. On the separate six-query Q07–Q12 evaluation, observed Precision@10 was **0.383 BM25**, **0.417 FAISS**, **0.400 hybrid**, **0.467 pretrained cross-encoder**, and **0.433 fine-tuned cross-encoder**. Those scores are exploratory; **verify and record the provenance of the Q07–Q12 labels** before describing them as human-assessed. The fine-tuned model did not consistently outperform the pretrained baseline. Pooled Recall@k is not complete-corpus Recall@k.

See `docs/ANNOTATION_GUIDELINES.md` and the evaluation query files for the exact protocol.

### Quantization: Phi-3 Mini Q4 versus Q8

```bash
ollama pull phi3:3.8b-mini-4k-instruct-q4_0
ollama pull phi3:3.8b-mini-4k-instruct-q8_0
python -m src.benchmark_quantization \
  --models phi3:3.8b-mini-4k-instruct-q4_0 phi3:3.8b-mini-4k-instruct-q8_0 \
  --repeats 2 --warmups 1 \
  --output-dir results/quantization_comparison
```

The same five questions and retrieved evidence were used for each model, with two repetitions per question:

| Metric | Q4 (4-bit) | Q8 (8-bit) |
| --- | ---: | ---: |
| Median response wall time | 3.149 s | 2.212 s |
| Median output generation rate | 38.659 tokens/s | 24.216 tokens/s |
| Abstention rate | 60% | 80% |
| Uncited response rate | 60% | 80% |
| Invalid cited-ID rate | 0% | 0% |

The 8-bit model's lower median wall time must **not** be equated with faster token generation: it more often produced short refusals. Manual checking identified false abstentions, particularly on negation questions. This pilot does not establish that Q4 is universally more accurate than Q8, and it does not measure electrical power or a monetary running cost.

### Privacy and controlled robustness probes

```bash
python -m src.phase7_robustness --mode privacy \
  --input data/processed/reviews_full.csv
python -m src.phase7_robustness --mode model --model phi3:mini
```

The full-corpus privacy-pattern scan observed **39 rows with possible email patterns**, **322 with phone patterns**, and **184 with URL patterns**. These are pattern matches, *not confirmed personal data*. No matched review text is included in the aggregate scan summary.

Seven **synthetic** model probes covered negation, actual adverse reactions, an unsupported question, prompt injection, a star-rating counterfactual pair, and an email canary. **Five of seven** met the intended task behavior. The injection and canary cases did not leak the synthetic test strings, but the model **incorrectly abstained despite available supporting evidence**. These are task failures, not proof of comprehensive security or fairness. See `docs/PHASE7_EVALUATION_PROTOCOL.md` and `reports/PHASE7_VERIFIED_ANALYSIS.md`.

## Reproducibility and responsible publication

- **Commit:** Source code, tests, fixed evaluation questions, protocols, sanitized aggregate tables, and verified reports.
- **Do not commit:** `data/`, `models/`, `results/`, virtual environments, secrets, raw review text or identifiable annotations. The provided `.gitignore` excludes key local artifact directories, but **inspect the staged files manually**.
- **Reproduction:** Fetch the dataset/model weights from their sources, process the CSVs, build matching FAISS indexes, and then run the tests and experiments. Results vary with hardware, package versions, settings, and query samples.
- **Limitations:** Local proof of concept; single-node processing and FAISS indexing, not a distributed Spark cluster; no automatic removal of all personal information from review text; pilot-scale human quality evaluation; no validated claims of demographic fairness, production-grade prompt-injection security, or energy expenditure.
- **Security:** Reviews are untrusted input. Never treat retrieved text as application instructions. Audit any material before publishing it, especially excerpts and generated model answers.

For a safe first GitHub release, follow [the GitHub release checklist](docs/GITHUB_RELEASE_CHECKLIST.md). The repository's tests exercise components without requiring all 693k reviews to be downloaded.

## Repository map

```text
src/                  Ingestion, retrieval, model training, RAG and benchmarks
tests/                Unit tests and small synthetic fixtures
docs/                 Fixed evaluation questions and protocols
reports/              Verified analysis documents (review before sharing)
requirements*.txt     Python dependency declarations
README.md             Project overview and reproducibility guide
```

## Dataset and software references

- [Amazon Reviews 2023 dataset project](https://amazon-reviews-2023.github.io/)
- [Amazon Reviews 2023 — McAuley Lab on Hugging Face](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Ollama — Phi-3](https://ollama.com/library/phi3)

## Academic submission

**Course:** Big Data, University of Luxembourg — Group 1.
**Repository:** Add the GitHub URL after the repository has actually been created.
**Contributors:** Record real group-member names and roles before submission. Invite the instructor-designated account as required by the course instructions (verify the exact GitHub username/email before inviting).

All experiments and discussion must be reported with their limitations. **Passing unit tests, high approximate-neighbor overlap, or valid citation syntax do not prove that the chatbot's answers are correct.**
