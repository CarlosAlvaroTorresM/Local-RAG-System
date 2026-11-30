#!/usr/bin/env python3
"""
ask-final-v3.3.e.py

Integrated RAG Masterpiece (diagnostic build):
- Adds retrieval/context logging to surface chunk text and slices.
- Adds fallback slice rule: if smart_slice finds no overlap, include first N sentences.
- Logs active system prompt for quick verification.
"""

import os
import re
import sys
import time
import logging
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional

import faiss
import numpy as np
import ollama

# ---------------- CONFIG & PATHS ----------------
BASE_DIR = Path(r"C:\manuscript_ai_v2\corpus_txt")
INDEX_PATH = BASE_DIR / "editor-final-v3.1.faiss"
CHUNKS_PATH = BASE_DIR / "editor-final-v3.1.faiss.txt"
EMBEDDINGS_PATH = BASE_DIR / "embeddings.npy"

EMBED_MODEL = "qwen3-embedding:4b"
GEN_MODEL = "qwen2.5:7b"

# ---------------- ADAPTIVE POLICIES ----------------
POLICIES = {
    "factual": {
        "topk": 5,
        "threshold": 0.5,
        "temperature": 0.0,
        "max_chunks": 5,
        "max_sentences": 5,
        "max_tokens": 150,
        "system_prompt": (
            "You are an expert analyst. Give best answer possible using the excerpts given. "
            "Do not explain your reasoning. Do not add commentary or uncertainty."
        )
    },
    "creative": {
        "topk": 8,
        "threshold": 0.25,
        "temperature": 0.7,
        "max_chunks": 5,
        "max_sentences": 6,
        "max_tokens": 512,
        "system_prompt": (
            "You are a master sci-fi analyst. Interpret themes, emotions, and symbolism "
            "while remaining strictly grounded in the provided excerpts."
        )
    }
}

# ---------------- LOGGING ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("v3.3.e-Masterpiece")

# ---------------- UTILITIES ----------------
def now(): return time.perf_counter()

def _extract_embedding(resp: Any) -> Optional[List[float]]:
    if resp is None:
        return None
    if isinstance(resp, dict):
        if "embedding" in resp and resp["embedding"]:
            return resp["embedding"]
        if "embeddings" in resp and resp["embeddings"]:
            first = resp["embeddings"][0]
            if isinstance(first, dict) and "embedding" in first:
                return first["embedding"]
            return first
        if "data" in resp and isinstance(resp["data"], list) and resp["data"]:
            first = resp["data"][0]
            if isinstance(first, dict) and "embedding" in first:
                return first["embedding"]
            for k in ("embedding", "vector", "emb"):
                if isinstance(first, dict) and k in first and first[k]:
                    return first[k]
    if isinstance(resp, (list, tuple)) and resp:
        first = resp[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            return first
        if isinstance(first, dict) and "embedding" in first:
            return first["embedding"]
    try:
        if hasattr(resp, "embedding") and getattr(resp, "embedding"):
            return getattr(resp, "embedding")
        if hasattr(resp, "embeddings") and getattr(resp, "embeddings"):
            emb_attr = getattr(resp, "embeddings")
            if isinstance(emb_attr, (list, tuple, np.ndarray)) and len(emb_attr) > 0:
                first = emb_attr[0]
                if isinstance(first, dict) and "embedding" in first:
                    return first["embedding"]
                return first
            if hasattr(emb_attr, "embedding") and getattr(emb_attr, "embedding"):
                return getattr(emb_attr, "embedding")
        if hasattr(resp, "data") and getattr(resp, "data"):
            data0 = getattr(resp, "data")[0]
            if isinstance(data0, dict) and "embedding" in data0:
                return data0["embedding"]
            if hasattr(data0, "embedding") and getattr(data0, "embedding"):
                return getattr(data0, "embedding")
    except Exception:
        pass
    return None

def embed_safe(text: str, model: str = EMBED_MODEL, retries: int = 3) -> np.ndarray:
    start = now()
    for i in range(retries):
        try:
            resp = ollama.embeddings(model=model, prompt=text)
            try:
                if isinstance(resp, dict):
                    keys = list(resp.keys())
                    types = {k: type(resp[k]).__name__ for k in keys}
                    logger.info("Ollama resp keys: %s types: %s", keys, types)
                elif isinstance(resp, list):
                    logger.info("Ollama resp is list length=%d first_type=%s", len(resp), type(resp[0]).__name__ if resp else "empty")
                else:
                    logger.info("Ollama resp type: %s", type(resp).__name__)
            except Exception:
                logger.info("Ollama resp logging failed (non-fatal).")

            raw_emb = _extract_embedding(resp)
            if raw_emb is not None:
                vec = np.array(raw_emb, dtype="float32").reshape(1, -1)
                try:
                    faiss.normalize_L2(vec)
                except Exception:
                    pass
                elapsed = now() - start
                logger.info("Embedding obtained shape=%s elapsed=%.3fs", vec.shape, elapsed)
                return vec
            else:
                logger.warning("No embedding found in response (attempt %d/%d).", i+1, retries)
        except Exception as e:
            logger.warning("Embedding retry %d failed: %s", i+1, e)
            time.sleep(0.5 * (2**i))
    elapsed = now() - start
    logger.error("Embedding failed after %.3fs and %d attempts.", elapsed, retries)
    raise RuntimeError(f"Critical Failure: Could not obtain embedding after {retries} attempts.")

# ---------------- INTENT ROUTING ----------------
def detect_mode(query: str) -> str:
    q = query.lower()
    factual_words = ["who", "what", "when", "where", "name", "identify", "count", "how many"]
    creative_words = ["analyze", "theme", "symbol", "why", "feel", "motivation", "psychology", "meaning"]
    f_score = sum(1 for kw in factual_words if kw in q)
    c_score = sum(1 for kw in creative_words if kw in q)
    if "mode:factual" in q: return "factual"
    if "mode:creative" in q: return "creative"
    return "creative" if c_score > f_score else "factual"

# ---------------- ENGINE CORE ----------------
def retrieve(index, chunks, query_vec, topk, target_dim):
    start = now()
    q = query_vec.copy()
    if q.shape[1] != target_dim:
        logger.info(f"Dim mismatch: {q.shape[1]} vs {target_dim}. Adjusting...")
        if q.shape[1] < target_dim:
            q = np.concatenate([q, np.zeros((1, target_dim - q.shape[1]), dtype="float32")], axis=1)
        else:
            q = q[:, :target_dim]
    D, I = index.search(q, topk)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx >= 0:
            results.append({
                "chunk_id": int(idx),
                "score": float(score),
                "text": chunks[int(idx)]
            })
    elapsed = now() - start
    logger.info("Retrieve completed topk=%d results=%d elapsed=%.3fs", topk, len(results), elapsed)
    return results

def smart_slice(text: str, query: str, max_sents: int) -> str:
    """
    Selects sentences within a chunk that match query keywords.
    If no overlap is found, returns the first max_sents sentences as a fallback.
    """
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    q_words = set(query.lower().split())
    scored = []
    for s in sents:
        score = len(set(s.lower().split()) & q_words)
        scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [s for _, s in scored[:max_sents] if s.strip()]
    # Fallback: if no overlap or selected empty, return first max_sents sentences
    if not selected:
        selected = sents[:max_sents]
    return " ".join(selected)

# ---------------- GENERATION ----------------
def generate_answer(query: str, contexts: List[str], policy: Dict):
    start = now()
    context_block = "\n\n---\n\n".join(contexts)
    prompt = f"EXCERPTS:\n{context_block}\n\nQUESTION:\n{query}\n\nANSWER:"
    try:
        try:
            res = ollama.chat(model=GEN_MODEL, messages=[{"role":"system","content":policy["system_prompt"]},{"role":"user","content":prompt}])
            if isinstance(res, dict):
                out = (res.get("message", {}) or {}).get("content", "").strip()
                elapsed = now() - start
                logger.info("Generation (chat) completed elapsed=%.3fs", elapsed)
                return out
        except Exception:
            pass
        res = ollama.generate(
            model=GEN_MODEL,
            system=policy["system_prompt"],
            prompt=prompt,
            options={
                "temperature": policy["temperature"],
                "num_predict": policy["max_tokens"]
            }
        )
        out = res.get("response", "").strip()
        elapsed = now() - start
        logger.info("Generation (generate) completed elapsed=%.3fs", elapsed)
        return out
    except Exception as e:
        elapsed = now() - start
        logger.error("Generation failed after %.3fs: %s", elapsed, e)
        return "Error generating response."

# ---------------- MAIN LOOP ----------------
def main():
    print(f"--- INITIALIZING {Path(__file__).name} ---")
    try:
        index = faiss.read_index(str(INDEX_PATH))
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            chunks = f.read().splitlines()
        print(f"Success: {len(chunks)} fragments indexed. Ready for query.")
    except Exception as e:
        print(f"Initialization Error: {e}")
        return

    while True:
        try:
            query = input("\n[Query]: ").strip()
            if query.lower() in ["exit", "quit"]:
                break
            if not query:
                continue

            start_time = now()

            mode = detect_mode(query)
            logger.info("Mode selected: %s", mode)
            policy = POLICIES[mode]

            # Log active system prompt for verification
            logger.info("System prompt in use: %s", policy.get("system_prompt", "<none>"))

            # Embedding
            emb_start = now()
            try:
                q_vec = embed_safe(query)
            except RuntimeError as e:
                logger.error("Embedding failed: %s", e)
                print("Embedding service unavailable. Run the selftest or check Ollama.")
                continue
            emb_elapsed = now() - emb_start
            logger.info("Embedding step elapsed=%.3fs", emb_elapsed)

            # Retrieval
            ret_start = now()
            matches = retrieve(index, chunks, q_vec, policy["topk"], index.d)
            ret_elapsed = now() - ret_start
            logger.info("Retrieval step elapsed=%.3fs", ret_elapsed)

            # Diagnostic: log retrieved chunks
            for m in matches:
                # safe access and truncate text preview
                chunk_id = m.get("chunk_id", -1)
                score = m.get("score", 0.0)
                text_preview = (m.get("text") or "")[:120].replace("\n", " ")
                logger.info("Retrieved chunk %d score=%.3f text=%s", chunk_id, score, text_preview)

            # Filter by confidence
            filtered = [m for m in matches if m.get("score", 0.0) >= policy["threshold"]]
            if not filtered:
                filtered = matches[:min(max(2, policy["topk"]), len(matches))]
                logger.info("No chunks passed threshold; using fallback %d chunks", len(filtered))
            else:
                logger.info("Filtered chunks count=%d", len(filtered))

            # Context building (Smart Slicing)
            ctx_start = now()
            final_contexts = []
            for m in filtered[:policy["max_chunks"]]:
                text = m.get("text", "")
                slice_text = smart_slice(text, query, policy["max_sentences"])
                final_contexts.append(slice_text)
            ctx_elapsed = now() - ctx_start
            logger.info("Context building elapsed=%.3fs contexts=%d", ctx_elapsed, len(final_contexts))

            # Diagnostic: log context slices
            for i, ctx in enumerate(final_contexts, 1):
                logger.info("Context slice %d: %s", i, (ctx or "")[:120].replace("\n", " "))

            # Generation
            gen_start = now()
            answer = generate_answer(query, final_contexts, policy)
            gen_elapsed = now() - gen_start
            logger.info("Generation step elapsed=%.3fs", gen_elapsed)

            # Performance & Output
            elapsed = now() - start_time
            print(f"\n{'='*20} {mode.upper()} RESPONSE ({elapsed:.2f}s) {'='*20}")
            print(answer if answer else "No response generated.")
            print("="*60)
            logger.info("Total query elapsed=%.3fs", elapsed)

        except KeyboardInterrupt:
            print("\nShutting down.")
            break
        except Exception:
            traceback.print_exc()

if __name__ == "__main__":
    main()