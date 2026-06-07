import os
from sentence_transformers import SentenceTransformer # type: ignore
from pinecone import Pinecone # type: ignore
from dotenv import load_dotenv # type: ignore

load_dotenv()

# Load same model we used for embedding
# MUST be the same model — same vector space
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("womens-health-512")

print("Ready! Type your question below.")
print("Type 'quit' to exit\n")

while True:
    # Take question from user
    question = input("Your question: ").strip()
    
    if question.lower() == "quit":
        break
    
    if not question:
        continue
    
    # Convert question to vector
    query_vector = model.encode(question).tolist()
    
    # Search Pinecone
    results = index.query(
        vector=query_vector,
        top_k=3,
        include_metadata=True  # include the text and source
    )
    
    print(f"\n--- Top 3 Results ---\n")
    
    for i, match in enumerate(results["matches"]):
        score = round(match["score"], 4)
        source = match["metadata"]["source"]
        text = match["metadata"]["text"]
        
        print(f"Result {i+1} (similarity score: {score})")
        print(f"Source: {source}")
        print(f"Text preview: {text[:300]}...")
        print("-" * 50)
    
    print()