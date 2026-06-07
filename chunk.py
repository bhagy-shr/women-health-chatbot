import os
import json
import tiktoken # type: ignore
from langchain_text_splitters import RecursiveCharacterTextSplitter # type: ignore

# This is the tokenizer OpenAI models use
# We use it to count tokens accurately
encoding = tiktoken.get_encoding("cl100k_base")

# This function counts tokens in a string
def count_tokens(text):
    return len(encoding.encode(text))

# Setup the splitter with your team's config
# chunk_size=512 tokens, chunk_overlap=70 tokens
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=70,
    length_function=count_tokens,  # measure in tokens not characters
)

# Folder where your scraped files are
data_folder = "data"
all_chunks = []

# Loop through each .md file
for filename in os.listdir(data_folder):
    if filename.endswith(".md"):
        filepath = os.path.join(data_folder, filename)
        
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        
        # Split into chunks
        chunks = splitter.split_text(text)
        
        # Save each chunk with metadata
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source": filename,          # which file
                "chunk_index": i,            # chunk number
                "token_count": count_tokens(chunk),  # how many tokens
                "text": chunk                # actual content
            })
        
        print(f"{filename} → {len(chunks)} chunks")

# Save all chunks to a JSON file
with open("chunks_512.json", "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, indent=2, ensure_ascii=False)

print(f"\nTotal chunks: {len(all_chunks)}")
print("Saved to chunks_512.json")