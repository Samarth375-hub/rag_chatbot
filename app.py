import time
import streamlit as st 
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from src.indexing import ingest_pdf
from  src.retrieval_and_generator import answer_query
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

st.set_page_config(page_title="Local RAG with Ollama",layout = "centered")

st.title("Local RAG App using Langchain + Ollama")
st.markdown("Upload PDF and ask questions - no external APIs needed.")


DATA_DIR="./data"
os.makedirs(DATA_DIR,exist_ok=True)
vector_db = "./chroma_db"
embedding_model = "all-MiniLM-L6-v2"


#side bar
with st.sidebar:
    st.header("RAG Info")
    st.write("Model in use: **llama3.2:1b")
    st.write("**Embedding model:** all-MiniLM-L6-v2")

    if "vector_info" in st.session_state:
        st.write(f"Indexed docs: {st.session_state.vector_info['docs']}")
        st.write(f"total chunks: {st.session_state.vector_info['chunks']}")

    if st.button("clear Chat"):
        st.session_state.chat_history = []
        st.success("chat history cleared")

if "chat_history" not in st.session_state:
    st.session_state.chat_history=[]

if "qa_chain" not in st.session_state or st.session_state.qa_chain is None:
    if os.path.exists(vector_db):
        embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        vector_store = Chroma(
            collection_name="ai_training_docs",
            embedding_function = embeddings,
            persist_directory=vector_db
        )
        st.session_state.vector_store = vector_store
        st.session_state.qa_chain = answer_query(vector_store)
        st.success("loaded existing vector DB")
st.header("Upload a PDF File")
uploaded_file = st.file_uploader('Choose a PDF file',type=["pdf"])

if uploaded_file:
    file_path = os.path.join(DATA_DIR,uploaded_file.name)
    with open(file_path,'wb') as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"file saved to {file_path}")

    if st.button("Ingest PDF"):
        t1= time.time()
        with st.spinner("Processing and embedding..."):
            vector_store, spilt_docs = ingest_pdf(file_path)
            st.session_state.vector_store = vector_store
            st.session_state.qa_chain = answer_query(vector_store)

            st.session_state.vector_info ={
                "docs": 1,
                "chunks":len(spilt_docs)
            }
        t2 = time.time()-t1
        st.success(f"total time for ingestion process:{t2:4f}")
        st.success("Ingestion Completed!")


st.header("Ask a question")
query = st.text_input("your question:")

if st.button("Get answer"):
    if not query.strip():
        st.warning("Please enter a question.")
    elif not st.session_state.qa_chain:
        st.error("Please ingest a document first.")
    else:
        t3 = time.time()
        placeholder = st.empty()
        with st.spinner("Thinking..."):
            st.session_state.qa_chain = answer_query(
                st.session_state.vector_store, 
                container=placeholder
            )
            result = st.session_state.qa_chain.invoke({"query":query})
            t4= time.time()-t3
            st.success(f" got the answer in time :{t4:4f}")
            answer = result["result"]
            sources = result["source_documents"]

            st.session_state.chat_history.append((query,answer,sources))

if "chat_history" in st.session_state and st.session_state.chat_history:

    for query, answer, sources in reversed(st.session_state.chat_history):
        st.write(f" You: {query}")
        st.write(f" Bot: {answer}")

        with st.expander("show sources"):
            for i , doc in enumerate(sources, 1):
                st.markdown(f"Sources {i}:")
                st.write(doc.page_content[:500] + "...")
            