# Phase 6A research protocol — full corpus vs scalable retrieval

## Research questions
1. Can the existing Group 1 cleaning pipeline process the entire Amazon All Beauty raw review file without loading all raw records into memory?
2. How do BM25, FAISS exact search, approximate HNSW, and hybrid RRF query times and index-building times vary between 10,000, 25,000, and 50,000 reviews?
3. Does HNSW reduce query latency while preserving agreement with exact nearest-neighbor retrieval?

## Controls
- Raw data and cleaning code unchanged from Phase 1.
- Cleaned 50k corpus chosen by seed 42, then shuffled with seed 43. Larger/smaller experimental corpora use **nested first-N subsets of this shuffled 50k sample**.
- Same query texts and preprocessing across all retrieval methods. Same MiniLM embeddings, calculated once for each document; shared vectors for the four retrieval variants.
- Same machine and constrained CPU threads as the earlier pilot, repeated query timings.
- Record construction/encoding times, serialized index storage, retrieval median/p95, ANN overlap@k, and hardware metadata.

## Report interpretation
- Present the full-data ETL results separately from the sample-based FAISS benchmark.
- Distinguish algorithm timings from end-to-end RAG response times.
- Report measurements and observed variability rather than assuming linear scalability or constant HNSW latency.
- Do not extrapolate benchmark performance to 700k or millions of reviews without explicitly labeling it as a hypothetical estimate.
- Full-dataset clean CSV and generated index files stay outside GitHub; project reproduction uses scripts and documented download instructions.
