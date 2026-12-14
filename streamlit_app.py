import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Load GEMINI_API_KEY from Streamlit Cloud Secrets into os.environ if present
if "GEMINI_API_KEY" in st.secrets:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

from app.ingestion import extract_and_chunk_pdf
from app.retrieval import HybridRetriever
from app.generator import generate_grounded_answer

st.set_page_config(
    page_title="Hybrid RAG & Citation Engine",
    layout="wide",
)

st.title("Production Hybrid RAG & Citation Engine")
st.caption("Dense Vector + BM25 Lexical Hybrid Retrieval | Grounded Gemini Citations | Source Chunk Verification")

if not os.getenv("GEMINI_API_KEY"):
    st.warning("GEMINI_API_KEY is missing. Add it to `.env` locally or in Streamlit Cloud → Settings → Secrets.")
    st.stop()

@st.cache_resource
def init_retriever():
    retriever = HybridRetriever()
    os.makedirs("data", exist_ok=True)
    indexed_files = []
    for fname in sorted(os.listdir("data")):
        if fname.lower().endswith(".pdf"):
            fpath = os.path.join("data", fname)
            chunks = extract_and_chunk_pdf(fpath)
            retriever.add_chunks(chunks)
            indexed_files.append((fname, len(chunks)))
    return retriever, indexed_files

retriever, preloaded_files = init_retriever()

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = {name: count for name, count in preloaded_files}

# Sidebar: PDF Ingestion & Retrieval Settings
st.sidebar.header("1. Document Knowledge Base")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF Documents",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    for uf in uploaded_files:
        if uf.name not in st.session_state.indexed_docs:
            save_path = os.path.join("data", uf.name)
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())
            with st.spinner(f"Chunking & indexing {uf.name}..."):
                chunks = extract_and_chunk_pdf(save_path)
                retriever.add_chunks(chunks)
                st.session_state.indexed_docs[uf.name] = len(chunks)
            st.sidebar.success(f"Indexed {uf.name} ({len(chunks)} chunks)")

if st.session_state.indexed_docs:
    st.sidebar.markdown("**Indexed Documents:**")
    for doc_name, n_chunks in st.session_state.indexed_docs.items():
        st.sidebar.write(f"- `{doc_name}` ({n_chunks} chunks)")
else:
    st.sidebar.info("No PDFs indexed yet. Upload a PDF above to start querying.")

st.sidebar.divider()
st.sidebar.header("2. Hybrid Retrieval Controls")
top_k = st.sidebar.slider("Top-K Chunks Retrieved", min_value=1, max_value=10, value=4)

# Main Query Interface
question = st.text_input(
    "Ask a grounded question across your indexed documents:",
    placeholder="e.g., What are the key findings, metrics, or compliance requirements stated in the document?",
)

if st.button("Search & Generate Cited Answer", type="primary") and question.strip():
    if not st.session_state.indexed_docs:
        st.error("Please upload at least one PDF in the sidebar first.")
    else:
        with st.spinner("Running hybrid BM25 + dense retrieval and generating grounded citations..."):
            retrieved_chunks = retriever.search(question, top_k=top_k)
            response = generate_grounded_answer(question, retrieved_chunks)

        res_dict = response.model_dump() if hasattr(response, "model_dump") else dict(response)

        st.subheader("Grounded Answer")
        answer_text = res_dict.get("answer") or res_dict.get("response") or str(res_dict)
        st.markdown(answer_text)

        # Render structured citations if present in RAGResponse
        citations = res_dict.get("citations") or res_dict.get("sources") or []
        if citations:
            st.subheader("Verified Citations")
            for idx, cit in enumerate(citations, start=1):
                if isinstance(cit, dict):
                    st.markdown(f"**[{idx}]** " + " | ".join(f"**{k}:** {v}" for k, v in cit.items()))
                else:
                    st.markdown(f"**[{idx}]** {cit}")

        # Show exact retrieved context chunks for transparency
        with st.expander(f"Inspect Top-{len(retrieved_chunks)} Retrieved Hybrid Chunks"):
            for i, chunk in enumerate(retrieved_chunks, start=1):
                st.markdown(f"**Chunk #{i}**")
                if isinstance(chunk, dict):
                    st.json(chunk)
                else:
                    st.text(str(chunk)) 