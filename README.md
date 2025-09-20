# Local RAG App using Langchain + Ollama

This project implements a **local Retrieval-Augmented Generation (RAG) chatbot**
- **langchain**  for orchestration
- **Ollama** for running LLMs locally,
- **ChromaDB** for vector storage,
- **HuggingFaceEmbeddings** for semantic search,
- **Streamlit** for an interactive UI.

## Project Architecture
1.**Preprocessing & Cleaning**
 - PDFs are loaded with 'PDFPlumber'
 - Text is cleaned to remove header/footers and special characters.

2. **Chunking**
 - Documents are split using 'RecusriveCharacterTextSpilitter' (chunk_size = 800, chun_overlap = 100)

3. **Embeddings**
 - Generated with 'all-MiniLM-L6-v2' (HuggingFace).
 - Stored persistently in ChromaDB under collection 'ai_trainig_docs'

4. **RAG Pipeline**
 - RetrievalQA retrieves top-5 chunks from chroma.
 - A custom prompt (qa_template.txt) is used to ensure well-structured answers.
 - LLM : llama3.2:1b (Ollama)

5. **Frontend(Streamlit)**
 - Upload PDF (s), ingest embeddings, and query interactively.
 -supports chat history and shows retrieved sources


 ## Setup Instructions
 ### 1. Clone Repo & Install Dependencies
 ```bash
 git clone <repo-url>
 cd >repo-folder>
 pip install -r requirements.txt
 ```
 ### 2. Start Ollama
 ```
 Ensure Ollama is installed and running locally 
 http://localhost:11434 - default port
 pull the model - ollama pull llama32.:1b
 ```

 ### 3. Run the Streamlit App
 ```
 streamlit run app.py
```
 ### 4. Demo Video Link
https://drive.google.com/file/d/1HV1EiXFfzglvJHGRCD7A9rjM1vYxmEKH/view?usp=drive_link


