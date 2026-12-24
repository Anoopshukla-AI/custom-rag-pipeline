from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

def get_openai_embeddings(model="text-embedding-3-small"):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")
    return OpenAIEmbeddings(model=model, openai_api_key=api_key)

def get_hf_embeddings(model_name="all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=model_name)

if __name__ == "__main__":
    # Test HF embeddings (no API key needed)
    embeddings = get_hf_embeddings()
    text = "This is a test document."
    query_result = embeddings.embed_query(text)
    print(f"Embedding length: {len(query_result)}")
