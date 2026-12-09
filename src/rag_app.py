"""Local Streamlit demo: python -m streamlit run src/rag_app.py"""
from pathlib import Path

import streamlit as st

from src.review_rag import ReviewRAG, create_retriever, is_abstention

st.set_page_config(page_title='Group 1 — Retail Review Intelligence', layout='wide')
st.title('Retail Review Intelligence')
st.caption('Group 1 · Amazon All Beauty (10k review development sample) · Local Phi-3 Mini')
st.info('Prototype: answers are based on retrieved reviews, not on all Amazon reviews. '
        'A retrieved source can be irrelevant; manually verify important claims.')

with st.sidebar:
    st.header('Settings')
    model = st.text_input('Ollama model', value='phi3:mini')
    top_k = st.slider('Number of retrieved reviews', 3, 10, 5)
    st.caption('Retrieval: BM25 + MiniLM/FAISS + Reciprocal Rank Fusion')
    st.caption('Text and model inference stay local (after model downloads).')

@st.cache_resource(show_spinner='Loading review search indexes and MiniLM...')
def get_retriever():
    return create_retriever()

question = st.text_input('Ask a question about customer reviews',
                         value='What evidence suggests that a beauty product caused skin irritation?')
if st.button('Analyze reviews', type='primary'):
    try:
        retriever = get_retriever()
        with st.spinner('Retrieving evidence and generating answer...'):
            result = ReviewRAG(retriever, model=model).answer(question, top_k=top_k, pool_k=30)
        st.subheader('Evidence-grounded answer')
        st.write(result['answer'])
        if result.get('answer_method') == 'extractive_negation_fallback':
            st.info('Evidence check: Phi-3 Mini initially declined to answer. '
                    'The application displayed exact no-irritation statements '
                    'from retrieved reviews instead. This is a rule-based '
                    'fallback, not an LLM-generated conclusion. Review the sources.')
        if result['citations']['unknown_cited_ids']:
            st.warning('Answer contains unknown review IDs. Do not treat those citations as verified.')
        if not result['citations']['has_citations']:
            if is_abstention(result['answer']):
                st.info('The model abstained. Check the retrieved evidence to confirm no relevant review was missed.')
            else:
                st.warning('Answer has no source citations. Check the retrieved evidence manually.')
        st.caption(f"Retrieval: {result['retrieval_seconds']:.3f}s | "
                   f"LLM generation: {result['generation_seconds']:.3f}s "
                   '(model loading not included in retrieval time)')
        with st.expander('Retrieved evidence', expanded=True):
            for i, row in enumerate(result['sources'], 1):
                st.markdown(f"**{i}. Review [{row['review_id']}]** — Product: {row['parent_asin']} "
                            f"— Rating: {row['rating']}/5")
                st.write(row['review_text'])
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
