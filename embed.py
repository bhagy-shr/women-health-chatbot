import os
import json
from sentence_transformers import SentenceTransformer  # type: ignore #from hugging face
from pinecone import Pinecone # type: ignore
from dotenv import load_dotenv # type: ignore
import time

load_dotenv()

# Load free HuggingFace embedding model
# This runs locally on your laptop — no API key needed
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded!\n")

# Connect to Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("womens-health-512")

# Load all chunks
with open("chunks_512.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks. Starting embedding...\n")

vectors = []

for i, chunk in enumerate(chunks):
    print(f"Embedding chunk {i+1}/{len(chunks)} from {chunk['source']}...")
    
    # Get embedding locally — no API call needed
    embedding = model.encode(chunk["text"]).tolist()
    
    # Prepare vector for Pinecone
    vectors.append({
        "id": f"{chunk['source']}-chunk-{chunk['chunk_index']}",
        "values": embedding,
        "metadata": {
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "token_count": chunk["token_count"],
            "text": chunk["text"]
        }
    })
    
    # Upload in batches of 10
    if len(vectors) == 10:
        index.upsert(vectors=vectors)
        print(f"  ✓ Uploaded batch to Pinecone")
        vectors = []
        time.sleep(0.5)

# Upload remaining vectors
if vectors:
    index.upsert(vectors=vectors)
    print(f"  ✓ Uploaded final batch to Pinecone")

print(f"\nDone! All 32 chunks embedded and stored in Pinecone.")
print("Your vector database is ready!")