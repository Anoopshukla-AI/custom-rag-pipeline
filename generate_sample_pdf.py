from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def create_pdf(filename):
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    
    text = [
        "Artificial Intelligence (AI) is intelligence demonstrated by machines.",
        "Retrieval-Augmented Generation (RAG) is a technique for enhancing LLMs.",
        "RAG works by retrieving relevant documents from a database.",
        "Vector databases like ChromaDB and FAISS are commonly used in RAG.",
        "Chunking is the process of splitting text into smaller pieces.",
        "Embeddings convert text into numerical vectors that machines can understand.",
        "OpenAI and HuggingFace provide popular embedding models.",
        "This is a sample PDF document for testing the RAG pipeline.",
    ]
    
    y = height - 40
    for line in text:
        c.drawString(40, y, line)
        y -= 20
        
    c.save()
    print(f"Sample PDF created: {filename}")

if __name__ == "__main__":
    create_pdf("sample_rag_doc.pdf")
