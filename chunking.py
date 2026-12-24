from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
import os

def get_pdf_text(pdf_path):
    loader = PyPDFLoader(pdf_path)
    return loader.load()

def fixed_size_chunking(documents, chunk_size=1000, chunk_overlap=100):
    splitter = CharacterTextSplitter(
        separator=" ",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    return splitter.split_documents(documents)

def recursive_chunking(documents, chunk_size=1000, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_documents(documents)

def semantic_chunking(documents, embeddings):
    splitter = SemanticChunker(embeddings)
    return splitter.split_documents(documents)

if __name__ == "__main__":
    # Example usage (would need a PDF and API key)
    pass
