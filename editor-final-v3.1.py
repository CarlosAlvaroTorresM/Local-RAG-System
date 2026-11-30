#!/usr/bin/env python3
r"""
editor-final-v3.1.py

Index builder (FAISS + qwen3-embedding:4b)

- Default input: C:\manuscript_ai_v2\test-two.txt
- Default output dir: C:\manuscript_ai_v2\corpus_txt
- Uses qwen3-embedding:4b (via ollama) to compute embeddings for indexing
- Produces atomic outputs:
    editor-final-v3.1.faiss
    editor-final-v3.1.faiss.txt
    embeddings.npy
- No manifest or pointer files are written (per request)
- Usage:
    python editor-final-v3.1.py
    python editor-final-v3.1.py --input "C:\path\to\manuscript.txt" --outdir "C:\manuscript_ai_v2\corpus_txt" --rebuild
"""
from pathlib import Path
import os
import sys
import time
import tempfile
import argparse
import traceback

try:
    import numpy as np
    import faiss
    import ollama
except Exception:
    print("Missing dependency. Install: pip install numpy faiss-cpu ollama-py")
    raise

# ---------------- Configuration (hardcoded names) ----------------
BASE_DIR = Path(r"C:\manuscript_ai_v2")
INPUT_FILE = BASE_DIR / "test-two.txt"
OUT_DIR = BASE_DIR / "corpus_txt"

# Hardcoded editor identity -> filenames
EDITOR_NAME = "editor-final"
EDITOR_VERSION = "v3.1"
INDEX_FILENAME = f"{EDITOR_NAME}-{EDITOR_VERSION}.faiss"
TXT_FILENAME = f"{EDITOR_NAME}-{EDITOR_VERSION}.faiss.txt"
EMBEDDINGS_FILENAME = "embeddings.npy"

# Embedding model (ollama)
EMBED_MODEL = "qwen3-embedding:4b"

# Chunking parameters (words)
CHUNK_WORDS = 50
CHUNK_OVERLAP_WORDS = 10

# Embedding batch size for local batching attempts (ollama may or may not support list batching)
EMBED_BATCH = 16

# Use inner product on normalized vectors for cosine similarity
USE_INDEX_IP = True

# ---------------- Utilities ----------------
def safe_write_text(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_chunks_", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def safe_write_numpy(path: Path, arr: "np.ndarray"):
    """
    Atomically save a numpy array to `path` (e.g., embeddings.npy).
    Writes to a temp file with a .tmp.npy suffix then renames into place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = str(path) + ".tmp.npy"
    try:
        np.save(tmp_npy, arr)
        os.replace(tmp_npy, str(path))
    except Exception:
        if os.path.exists(tmp_npy):
            os.remove(tmp_npy)
        raise

def safe_write_index(path: Path, index: "faiss.Index"):
    """
    Atomically write FAISS index to path.tmp then rename into place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    try:
        faiss.write_index(index, tmp)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def chunk_text_by_words(text: str, chunk_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP_WORDS):
    words = text.split()
    if chunk_words <= 0:
        raise ValueError("chunk_words must be > 0")
    step = max(1, chunk_words - overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_words])
        if chunk:
            chunks.append(chunk)
    return chunks

def health_probe(index: "faiss.Index", embeddings: np.ndarray, min_score: float = 0.0):
    """
    Run a simple probe using the first embedding to ensure index returns a neighbor.
    Raises RuntimeError on failure.
    """
    if embeddings.ndim != 2:
        raise RuntimeError("Embeddings array malformed")
    probe = embeddings[0:1]
    if probe.shape[1] != index.d:
        raise RuntimeError("Embedding dimension mismatch with index")
    if USE_INDEX_IP:
        faiss.normalize_L2(probe)
    D, I = index.search(probe, 1)
    if I.size == 0 or I[0][0] < 0:
        raise RuntimeError("Health probe returned no neighbor")
    if min_score > 0 and float(D[0][0]) < min_score:
        raise RuntimeError("Health probe similarity below threshold")
    return True

# ---------------- Embedding helpers (ollama) ----------------
def embed_chunk_with_ollama(chunk: str):
    """
    Single-chunk embedding call via ollama. Returns a numpy float32 vector.
    """
    res = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)
    vec = np.array(res["embedding"], dtype="float32")
    return vec

def embed_chunks_batch_try(chunks):
    """
    Try to embed a list of chunks in a single call if ollama supports batching.
    If batching is not supported or fails, raise an exception to fall back to per-chunk calls.
    """
    # Some ollama clients accept a list; try and see.
    try:
        res = ollama.embeddings(model=EMBED_MODEL, prompt=chunks)
        # Expect res to be a list of dicts or a dict with 'embedding' per item.
        # Normalize to list of vectors:
        if isinstance(res, list):
            vecs = [np.array(r["embedding"], dtype="float32") for r in res]
        elif isinstance(res, dict) and "embedding" in res and isinstance(res["embedding"], list):
            # single embedding returned for whole batch -> treat as failure
            raise RuntimeError("Batch embedding returned single vector")
        else:
            raise RuntimeError("Unexpected batch response format")
        return vecs
    except Exception:
        raise

# ---------------- Index build ----------------
def build_index(input_file: Path,
                out_dir: Path,
                index_filename: str = INDEX_FILENAME,
                txt_filename: str = TXT_FILENAME,
                embeddings_filename: str = EMBEDDINGS_FILENAME,
                chunk_words: int = CHUNK_WORDS,
                overlap_words: int = CHUNK_OVERLAP_WORDS,
                embed_batch: int = EMBED_BATCH):
    start_all = time.perf_counter()
    input_file = Path(input_file)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        print(f"[ERROR] Input file not found: {input_file}")
        return False

    with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    if not text:
        print(f"[ERROR] Input file is empty: {input_file}")
        return False

    chunks = chunk_text_by_words(text, chunk_words=chunk_words, overlap=overlap_words)
    print(f"✓ Loaded input ({len(text)} chars). Prepared {len(chunks)} chunks.")

    # Save chunk text file (one chunk per line)
    txt_path = out_dir / txt_filename
    safe_write_text(txt_path, chunks)
    print(f"✓ Saved chunk text file: {txt_path}")

    # Probe embedding to determine dimension
    try:
        sample_vec = embed_chunk_with_ollama(chunks[0])
    except Exception as e:
        print(f"[ERROR] Failed to probe embedding model ({EMBED_MODEL}): {e}")
        traceback.print_exc()
        return False
    dim = int(sample_vec.shape[0])
    print(f"✓ Embedding dimension detected: {dim} (model: {EMBED_MODEL})")

    # Prepare embeddings array
    n = len(chunks)
    embeddings = np.zeros((n, dim), dtype="float32")

    # Attempt batched embedding in groups; fall back to per-chunk if batch fails
    t0 = time.perf_counter()
    i = 0
    while i < n:
        end = min(n, i + embed_batch)
        batch = chunks[i:end]
        try:
            vecs = embed_chunks_batch_try(batch)
            for j, v in enumerate(vecs):
                embeddings[i + j] = v
            print(f"  Embedded chunks {i+1}-{end} / {n} (batched)")
        except Exception:
            # Fall back to per-chunk embedding for this batch
            for j, chunk in enumerate(batch):
                try:
                    v = embed_chunk_with_ollama(chunk)
                    embeddings[i + j] = v
                    print(f"  Embedded chunk {i + j + 1}/{n} in {time.perf_counter() - t0:.2f}s")
                except Exception as e:
                    print(f"[ERROR] Failed to embed chunk {i + j} : {e}")
                    traceback.print_exc()
                    return False
        i = end
    t1 = time.perf_counter()
    print(f"✓ Embeddings computed in {t1 - t0:.2f}s")

    # Normalize for cosine similarity if using inner product index
    if USE_INDEX_IP:
        faiss.normalize_L2(embeddings)

    # Build FAISS index
    index_path = out_dir / index_filename
    print("✓ Building FAISS index...")
    if USE_INDEX_IP:
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Write index atomically
    try:
        safe_write_index(index_path, index)
    except Exception as e:
        print(f"[ERROR] Failed to write FAISS index: {e}")
        traceback.print_exc()
        return False
    print(f"✓ FAISS index saved to: {index_path}")

    # Persist embeddings atomically
    embeddings_path = out_dir / embeddings_filename
    try:
        safe_write_numpy(embeddings_path, embeddings)
    except Exception as e:
        print(f"[ERROR] Failed to write embeddings: {e}")
        traceback.print_exc()
        return False
    print(f"✓ Embeddings saved to: {embeddings_path}")

    # Final verification: health probe using the just-written index and embeddings
    try:
        loaded_index = faiss.read_index(str(index_path))
        health_probe(loaded_index, embeddings)
        print("✓ Health probe passed")
    except Exception as e:
        print(f"[ERROR] Health probe failed: {e}")
        traceback.print_exc()
        # Keep artifacts for inspection; do not remove them automatically
        return False

    duration = time.perf_counter() - start_all
    print(f"\n✓ SUCCESS: Index build complete in {duration:.1f}s")
    print(f"  Index: {index_path}")
    print(f"  Chunks text: {txt_path}")
    print(f"  Embeddings: {embeddings_path}")
    return True

# ---------------- CLI ----------------
def main():
    parser = argparse.ArgumentParser(description="editor-final-v3.1.py - build FAISS index with qwen3-embedding:4b")
    parser.add_argument("--input", "-i", type=str, default=str(INPUT_FILE), help="Input text file")
    parser.add_argument("--outdir", "-o", type=str, default=str(OUT_DIR), help="Output directory for index and chunks")
    parser.add_argument("--batch", type=int, default=EMBED_BATCH, help="Embedding batch size (attempted)")
    parser.add_argument("--chunk-words", type=int, default=CHUNK_WORDS, help="Chunk size in words")
    parser.add_argument("--overlap-words", type=int, default=CHUNK_OVERLAP_WORDS, help="Chunk overlap in words")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild index even if files exist")
    args = parser.parse_args()

    input_file = Path(args.input)
    out_dir = Path(args.outdir)

    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = out_dir / INDEX_FILENAME
    if index_path.exists() and not args.rebuild:
        print(f"[INFO] Index already exists at {index_path}. Use --rebuild to force rebuild.")
        sys.exit(0)

    try:
        ok = build_index(input_file=input_file,
                         out_dir=out_dir,
                         index_filename=INDEX_FILENAME,
                         txt_filename=TXT_FILENAME,
                         embeddings_filename=EMBEDDINGS_FILENAME,
                         chunk_words=args.chunk_words,
                         overlap_words=args.overlap_words,
                         embed_batch=args.batch)
        if not ok:
            print("[ERROR] build_index returned failure. See logs above.")
            sys.exit(2)
    except Exception as e:
        print(f"\n[ERROR] Indexing failed: {e}")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
