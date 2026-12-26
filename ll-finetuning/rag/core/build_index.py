"""
core/build_index.py

Builds FAISS vector index and metadata pickle file from corpus text documents.
"""

import os
import sys
import pickle
import faiss

# Resolve system paths
CORE_DIR = os.path.dirname(os.path.abspath(__file__))
RAG_DIR = os.path.dirname(CORE_DIR)
# rag/core/__init__.py does `from rag.core.config import *`, which needs the
# REPO ROOT (the dir CONTAINING the `rag` package) on sys.path, not rag/ itself
# -- otherwise `python3 rag/core/build_index.py` dies with
# `ModuleNotFoundError: No module named 'rag'`. abspath (not realpath) keeps the
# repo's `rag` symlink/junction view, so dirname(RAG_DIR) is the real root.
REPO_ROOT = os.path.dirname(RAG_DIR)
for _p in (RAG_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)  # REPO_ROOT ends up first -> canonical `core` + importable `rag`

from core.config import (
    CORPUS_DIR,
    INDEX_PATH,
    META_PATH,
    FAISS_INDEX_DIR,
    EMBED_MODEL
)
from core.services.embedding_service import get_embedding_service


def build():
    print("=" * 60)
    print("Building Document FAISS Index")
    print(f"Corpus Directory: {CORPUS_DIR}")
    print(f"Index Target:     {INDEX_PATH}")
    print("=" * 60)

    if not os.path.exists(CORPUS_DIR):
        raise FileNotFoundError(f"Corpus directory not found: {CORPUS_DIR}")

    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

    print(f"\nLoading embedding model: {EMBED_MODEL}...")
    model = get_embedding_service(EMBED_MODEL)

    documents = []
    metadata = []

    print("\nReading corpus documents...")
    for root, _, filenames in os.walk(CORPUS_DIR):
        for filename in sorted(filenames):
            if filename.endswith(".txt") or filename.endswith(".md"):
                filepath = os.path.join(root, filename)
                # Use relative path as display name
                rel_path = os.path.relpath(filepath, CORPUS_DIR)
                try:
                    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read().strip()
                        if text:
                            documents.append(text)
                            metadata.append({
                                "filename": rel_path.replace("\\", "/"),
                                "text": text,
                                "chunk_id": os.path.splitext(rel_path)[0].replace("\\", "/")
                            })
                except Exception as e:
                    print(f"[WARNING] Could not read {rel_path}: {e}")

    if not documents:
        print("[WARNING] No documents found in corpus directory.")
        return

    print(f"Loaded {len(documents)} document(s).")
    print("Generating embeddings...")

    embeddings = model.encode(documents, show_progress_bar=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)

    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("\nIndex built and saved successfully.")
    print(f"Saved FAISS Index: {INDEX_PATH}")
    print(f"Saved Metadata:    {META_PATH}")


if __name__ == "__main__":
    build()