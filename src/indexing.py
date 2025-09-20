import re
import chromadb
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


vector_db = "./chroma_db"
embedding_model = "all-MiniLM-L6-v2"



def clean_text(text:str) -> str:
    text = re.sub(r'\n\s*\n','\n\n',text)
    text = re.sub(r'^Header phrase.*\n','',text,flags=re.MULTILINE)
    text = re.sub(r'\nFooter phrase.*$','',text, flags=re.MULTILINE)
    text = re.sub(r'[^\x00-\x7F]+','',text)
    text = text.strip()
    return text

def ingest_pdf(file_path:str):
    loader = PDFPlumberLoader(file_path)
    docs = loader.load()
    cleaned_docs = []

    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
        cleaned_docs.append(doc)


    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap = 100)

    split_docs = splitter.split_documents(cleaned_docs)
    # print(split_docs[:3])

    embedding_creation = HuggingFaceEmbeddings(model_name = embedding_model)

    vector_store = Chroma(
        collection_name="ai_training_docs",
        embedding_function=embedding_creation,
        persist_directory=vector_db
    )

    vector_store.add_documents(split_docs)
    
    
    print("Documents are stored and ready to Q/A")
    return vector_store,split_docs




