import os
import json
from sentence_transformers import SentenceTransformer # type: ignore
from pinecone import Pinecone # type: ignore
from dotenv import load_dotenv # type: ignore

load_dotenv()

# Load model
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to all 3 indexes
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
indexes = {
    "256":  pc.Index("womens-health-256"),
    "512":  pc.Index("womens-health-512"),
    "1024": pc.Index("womens-health-1024"),
}

# Your 5 test questions
questions = [
    "What are the symptoms of PCOS?",
    "What are the phases of the menstrual cycle?",
    "What does vaginal discharge color indicate?",
    "When does a girl get her first period?",
    "What causes PMS?",
]

# Expected source for each question
expected_sources = [
    "pcos.md",
    "menstrual_cycle.md",
    "vaginal_discharge.md",
    "first_period.md",
    "pms_symptoms.md",
]

print("\n" + "="*70)
print("COMPARISON STUDY — RAG Chunk Size Evaluation")
print("="*70)

results_summary = []

for q_idx, (question, expected) in enumerate(zip(questions, expected_sources)):
    print(f"\nQ{q_idx+1}: {question}")
    print(f"Expected source: {expected}")
    print("-" * 70)

    query_vector = model.encode(question).tolist()
    row = {"question": question, "expected": expected}

    for chunk_size, index in indexes.items():
        results = index.query(
            vector=query_vector,
            top_k=3,
            include_metadata=True
        )

        top_match = results["matches"][0]
        top_score = round(top_match["score"], 4)
        top_source = top_match["metadata"]["source"]
        correct = "✅" if top_source == expected else "❌"

        # Check if correct source appears anywhere in top 3
        top3_sources = [m["metadata"]["source"] for m in results["matches"]]
        in_top3 = "✅" if expected in top3_sources else "❌"

        print(f"  Chunk {chunk_size:>4} tokens → score: {top_score} | source: {top_source} | correct@1: {correct} | correct@3: {in_top3}")

        row[f"score_{chunk_size}"] = top_score
        row[f"correct_{chunk_size}"] = correct
        row[f"top3_{chunk_size}"] = in_top3

    results_summary.append(row)

# Save results to JSON
with open("comparison_results.json", "w", encoding="utf-8") as f:
    json.dump(results_summary, f, indent=2, ensure_ascii=False)

print("\n" + "="*70)
print("SUMMARY TABLE")
print("="*70)
print(f"{'Question':<45} {'256':>8} {'512':>8} {'1024':>8}")
print("-" * 70)
for row in results_summary:
    q = row["question"][:43] + ".." if len(row["question"]) > 43 else row["question"]
    print(f"{q:<45} {row['score_256']:>8} {row['score_512']:>8} {row['score_1024']:>8}")

print("\nResults saved to comparison_results.json")
print("Done!")