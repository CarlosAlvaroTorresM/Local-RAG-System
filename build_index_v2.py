import os
import time
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --- QA POINT 1-4: PATHS & DRIVES ---
# HARD-LOCKED TO C: DRIVE. NO D-DRIVE REFERENCES.
SOURCE_FILE = r"C:\localAI\test-two.txt"
OUTPUT_DIR = r"C:\localAI"
INDEX_FILE = os.path.join(OUTPUT_DIR, "novel_index.faiss")
TEXT_FILE = os.path.join(OUTPUT_DIR, "novel_index.faiss.txt")

# --- QA POINT 5-7: HARDWARE PROTECTION ---
print("[QA] Initializing Librarian (all-MiniLM-L6-v2) in Offline Mode...")
os.environ['TRANSFORMERS_OFFLINE'] = '1'
try:
    # 384-dimension model verified as the fastest for i3
    model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
except Exception as e:
    print(f"[ERROR] Could not load local model: {e}")
    exit()

# --- QA POINT 8-10: INPUT VALIDATION ---
if not os.path.exists(SOURCE_FILE):
    print(f"[CRITICAL ERROR] Missing source: {SOURCE_FILE}")
    exit()

print(f"[QA] Reading manuscript: {SOURCE_FILE}")
with open(SOURCE_FILE, "r", encoding="utf-8") as f:
    full_text = f.read()

# --- QA POINT 11-14: CHUNKING & RAM MANAGEMENT ---
# Windowing logic to prevent 8GB RAM bottleneck
size = 500
overlap = 100
chunks = [full_text[i:i + size] for i in range(0, len(full_text), size - overlap)]
print(f"[QA] Manuscript split into {len(chunks)} fragments.")

# --- QA POINT 15-17: THERMAL GUARD & VECTORIZATION ---
print("[QA] Starting Vectorization. Thermal guard active (0.1s/10 chunks).")
embeddings = []
for i, chunk in enumerate(chunks):
    # Encoding one by one to keep the i3 CPU stable
    embeddings.append(model.encode([chunk])[0])
    if i % 10 == 0:
        time.sleep(0.1) # Prevents CPU thermal throttling (Magister Fix)
        if i % 50 == 0:
            print(f"Progress: {i}/{len(chunks)} chunks processed...")

# --- QA POINT 18-20: FAISS ARTIFACT CREATION ---
print("[QA] Finalizing save to C:\\localAI...")
embedding_matrix = np.array(embeddings).astype('float32')
index = faiss.IndexFlatL2(embedding_matrix.shape[1])
index.add(embedding_matrix)

# Saving to root of C:\localAI
faiss.write_index(index, INDEX_FILE)
with open(TEXT_FILE, "w", encoding="utf-8") as f:
    for chunk in chunks:
        # Clean newlines to keep the text map readable
        f.write(chunk.replace('\n', ' ') + "\n")

print("\n--- BUILD SUCCESS ---")
print(f"Artifact 1 (Index): {INDEX_FILE}")
print(f"Artifact 2 (Text Map): {TEXT_FILE}")