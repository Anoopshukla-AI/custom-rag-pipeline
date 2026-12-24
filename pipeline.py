import os
import argparse
from chunking import get_pdf_text, fixed_size_chunking, recursive_chunking, semantic_chunking
from embeddings import get_openai_embeddings, get_hf_embeddings
from vectorstore import setup_chromadb, query_vector_store
from dotenv import load_dotenv

load_dotenv()

def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline from Scratch")
    parser.add_argument("--pdf", type=str, required=True, help="Path to the PDF file")
    parser.add_argument("--strategy", type=str, choices=["fixed", "recursive", "semantic"], default="recursive", help="Chunking strategy")
    parser.add_argument("--embeddings", type=str, choices=["openai", "hf"], default="hf", help="Embedding model to use")
    parser.add_argument("--query", type=str, help="Query to run against the RAG pipeline")
    
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"Error: File {args.pdf} not found.")
        return

    print(f"--- Loading PDF: {args.pdf} ---")
    documents = get_pdf_text(args.pdf)

    print(f"--- Using Embeddings: {args.embeddings} ---")
    if args.embeddings == "openai":
        embeddings = get_openai_embeddings()
    else:
        embeddings = get_hf_embeddings()

    print(f"--- Chunking Strategy: {args.strategy} ---")
    if args.strategy == "fixed":
        chunks = fixed_size_chunking(documents)
    elif args.strategy == "recursive":
        chunks = recursive_chunking(documents)
    elif args.strategy == "semantic":
        chunks = semantic_chunking(documents, embeddings)

    print(f"Total chunks created: {len(chunks)}")

    print(f"--- Setting up ChromaDB ---")
    vector_db = setup_chromadb(chunks, embeddings)

    if args.query:
        print(f"--- Querying: {args.query} ---")
        results = query_vector_store(vector_db, args.query)
        print("\nTop Results:")
        for i, res in enumerate(results):
            print(f"\nResult {i+1}:")
            print(res.page_content)
    else:
        print("No query provided. Pipeline setup complete.")

if __name__ == "__main__":
    main()
