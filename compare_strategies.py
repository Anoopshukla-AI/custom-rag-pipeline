import subprocess

strategies = ["fixed", "recursive", "semantic"]
query = "What is chunking and why is it used?"

print(f"Comparing RAG strategies for query: '{query}'\n")

for strategy in strategies:
    print(f"--- Strategy: {strategy.upper()} ---")
    result = subprocess.run(
        ["python", "pipeline.py", "--pdf", "sample_rag_doc.pdf", "--strategy", strategy, "--embeddings", "hf", "--query", query],
        capture_output=True,
        text=True
    )
    if result.returncode == 0:
        # Extract the results part
        output = result.stdout
        if "Top Results:" in output:
            print(output.split("Top Results:")[1].strip())
        else:
            print("No results found or error in output.")
    else:
        print(f"Error running strategy {strategy}: {result.stderr}")
    print("\n" + "="*50 + "\n")
