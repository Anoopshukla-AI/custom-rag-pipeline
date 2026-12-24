from langchain_community.vectorstores import Chroma
import os

def setup_chromadb(documents, embeddings, persist_directory="./chroma_db"):
    # Ensure directory exists
    if not os.path.exists(persist_directory):
        os.makedirs(persist_directory)
    
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vector_db

def load_chromadb(embeddings, persist_directory="./chroma_db"):
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)

def query_vector_store(vector_db, query, k=3):
    return vector_db.similarity_search(query, k=k)
