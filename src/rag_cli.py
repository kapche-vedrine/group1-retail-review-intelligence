"""Launch RAG from a terminal: python -m src.rag_cli --query '...'"""
import argparse
import json
from pathlib import Path

from src.review_rag import ReviewRAG, create_retriever


def main():
    p = argparse.ArgumentParser(description='Local Phi-3 Mini RAG assistant for beauty reviews')
    p.add_argument('--query', required=True)
    p.add_argument('--input', default='data/processed/reviews_10k.csv')
    p.add_argument('--index-dir', default='data/indexes/all_beauty_10k')
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--pool-k', type=int, default=30)
    p.add_argument('--model', default='phi3:mini')
    p.add_argument('--json-output', type=Path, default=None)
    args = p.parse_args()
    retriever = create_retriever(args.input, args.index_dir)
    result = ReviewRAG(retriever, model=args.model).answer(args.query, args.top_k, args.pool_k)
    print('\nANSWER:\n' + result['answer'])
    print('\nRETRIEVED SOURCES (review IDs + short previews):')
    for i, row in enumerate(result['sources'], 1):
        print(f"{i}. [{row['review_id']}] | Product={row['parent_asin']} | "
              f"Rating={row['rating']} | {row['review_text'][:160]}")
    print('\nMEASUREMENTS:')
    print(f"Retrieval: {result['retrieval_seconds']:.3f}s | "
          f"Generation: {result['generation_seconds']:.3f}s")
    if result['citations']['unknown_cited_ids']:
        print('WARNING: LLM cited unknown review IDs: ' + str(result['citations']['unknown_cited_ids']))
    if not result['citations']['has_citations']:
        print('NOTE: No review citations in answer; verify support manually.')
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Saved output:', args.json_output)


if __name__ == '__main__':
    main()
