from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import streamlit as st
from langchain.callbacks.base import BaseCallbackHandler

class StreamlitCallbackHandler(BaseCallbackHandler):
    def __init__(self,container):
        self.container = container
        self.text = ""

    def on_llm_new_token(self,
                         token:str,
                         **kwargs):
        self.text += token
        self.container.markdown(self.text)


def load_template(
        file_path:str
) -> str:
    with open(file_path,"r",encoding="utf-8") as f:
        return f.read()


def answer_query(vector_store,container = None):
    
    prompt_template = load_template("./templates/qa_template.txt")
    prompt = PromptTemplate(
        template = prompt_template,
        input_variables=["context","question"]

    )
    callbacks = [StreamlitCallbackHandler(container)] if container else []

    llm = ChatOllama(model = "llama3.2:1b",streaming = True, callbacks=callbacks)

    qa = RetrievalQA.from_chain_type(llm = llm,
                                     retriever = vector_store.as_retriever(search_kwargs={"k":5}),
                                     return_source_documents = True,
                                     chain_type="stuff",
                                     chain_type_kwargs={"prompt":prompt})
    
    
    return qa
