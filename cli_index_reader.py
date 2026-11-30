import faiss
import numpy as np
import os
import time
import subprocess
import requests
from sentence_transformers import SentenceTransformer
import ollama

# --- 1. THE SILENT AUTO-IGNITION ---
def start_ollama():
    try:
        # Check if Ollama is already running
        requests.get("http://localhost:11434", timeout=1)
    except requests.exceptions.ConnectionError:
        print("[SYSTEM] Ollama is offline. Starting silent engine...")
        # Launching 'ollama serve' hidden in the background
        subprocess.Popen(["ollama", "serve"], 
                         creationflags=subprocess.CREATE_NO_WINDOW)
        print("[SYSTEM] Warming up engine (6 seconds)...")
        time.sleep(6) 

start_ollama()

boot_start = time.time()

# --- 2. PATHS (C:\localAI) ---
VAULT_DIR = r"C:\localAI"
INDEX_PATH = os.path.join(VAULT_DIR, "novel_index.faiss")
TEXT_PATH = os.path.join(VAULT_DIR, "novel_index.faiss.txt")
MODEL_NAME = "qwen2.5:3b"

# --- 3. THE LIBRARIAN ---
os.environ['TRANSFORMERS_OFFLINE'] = '1'
embed_model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)

# --- 4. LOAD THE VAULT ---
if not os.path.exists(INDEX_PATH):
    print(f"[ERROR] Index not found at {INDEX_PATH}")
    exit()

index = faiss.read_index(INDEX_PATH)
with open(TEXT_PATH, "r", encoding="utf-8") as f:
    text_chunks = [line.strip() for line in f.readlines()]

def retrieve(query, k=2):
    query_vec = embed_model.encode([query])
    distances, indices = index.search(np.array(query_vec).astype('float32'), k)
    return [text_chunks[i] for i in indices[0] if i < len(text_chunks)]

boot_elapsed = time.time() - boot_start
print(f"\nCLI reader loaded in {boot_elapsed:.2f} seconds")

# --- 5. INTERFACE ---
print("\n--- System Ready (Silent Mode) ---")
print("Type 'exit' to close.\n")

while True:
    user_query = input("user: ").strip()
    if not user_query: continue
    if user_query.lower() in ['exit', 'quit']: break

    query_start = time.time()
    print("Thinking...", end="\r") 
    
    try:
        context_fragments = retrieve(user_query)
        context_text = " ".join(context_fragments)

        prompt = f"Context: {context_text}\n\nQuestion: {user_query}\n\nRule: Answer in 20 words or less."
        response = ollama.generate(model=MODEL_NAME, prompt=prompt)
        
        elapsed_query = time.time() - query_start
        print(f"({elapsed_query:.2f} seconds):")
        print(f" > {response['response'].strip()}")
        print("-" * 30)
    except Exception as e:
        print(f"\n[ERROR]: {e}")