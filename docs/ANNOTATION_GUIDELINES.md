# Human Annotation Protocol — Group 1 (Pilot)

**Goal:** judge whether a particular review directly answers a particular retrieval question. Do not equate keyword overlap, similarity scores, or review stars with relevance.

## Independent labeling procedure

1. Two group members separately receive `annotator_A.csv` and `annotator_B.csv`.
2. Each opens their own copy in Excel or VS Code, and fills ONLY `relevance_0_1_2` (and optionally `reason_optional`).
3. Each member judges using the **full review text**, independently, without seeing the BM25/FAISS rankings or the other person's ratings.
4. Rating definitions:
   - **2 = fully relevant.** Text explicitly supports the specific claim asked in the question. Example, for "caused a rash", the author reports a rash resulting from use.
   - **1 = partially relevant.** Review discusses the topic or a related issue but does not clearly establish the precise requested claim. Example, "skin feels dry" when asked about rash.
   - **0 = irrelevant or contradictory.** Review does not answer, or states the opposite. Example, "no rash" for "caused a rash".
5. For **negation questions**, interpret the negative literally. "No rash" is relevant to "did not cause a rash" and NOT fully relevant to "caused a rash".
6. Do not infer hidden facts from star ratings. A 5-star review can still report a bad event; a 1-star review can complain about delivery, not a rash.
7. If review is unclear or truncated, record 1 (partial) or 0 (unrelated) as appropriate and write a reason; do not guess.
8. When both have finished, run `python -m src.annotation_pipeline merge`. The pipeline computes raw agreement and Cohen's kappa; disagreed rows appear in `disagreements.csv`.
9. Discuss disagreements and fill only the blank `relevance_0_1_2` cells in `final_labels.csv`. Preserve other fields. Do not silently overwrite independent originals.
10. Run `python -m src.annotation_pipeline evaluate --k 10` once all disagreements are resolved. It reports P@10 (grade 2), MRR@10 (grade 2), nDCG@10 (graded), and **pooled** recall@10.

## Limits and scientific integrity

- This is a **pilot**, not the final benchmark. Extend to 40–60 questions with balanced intents after refining guidelines. Pilot sample includes only first 6 of 12 queries by default.
- Relevance is **query-specific**, not determined by retrieval algorithm or rating polarity.
- Candidate pooling does not find all relevant documents. `pooled_recall_at_k` is recall relative to the annotated union only; it is **NOT** full-corpus recall.
- For trained rerankers, split at the **query level** into train/validation/test BEFORE tuning. Do not train on the held-out final evaluation queries. Avoid model leakage.
- Document group member identities only in your private process log, not raw public user IDs. Avoid publishing raw review content in GitHub; keep data / annotations local where permitted.
- Preserve the exact dataset version, manifest, seeds, index configuration, hardware details, and timestamped results.
