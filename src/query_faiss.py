import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

# ------------------------------
# PATHS
# ------------------------------
ROOT = Path(__file__).resolve().parents[1]
EMBED_DIR = ROOT / "embeddings"

EMBEDDINGS_PATH = EMBED_DIR / "embeddings.npy"
METADATA_PATH = EMBED_DIR / "metadata.csv"
FAISS_INDEX_PATH = EMBED_DIR / "medrag_index.faiss"

MODEL_NAME = "multi-qa-mpnet-base-dot-v1"


# ------------------------------
# LOAD RESOURCES
# ------------------------------
def load_resources():
    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError("FAISS index not found. Run embeddings step first.")
    
    print("🔍 Loading FAISS index...")
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    print("📄 Loading metadata...")
    metadata = pd.read_csv(METADATA_PATH)

    print("🧠 Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    return index, metadata, model


# ------------------------------
# ENCODE QUERY
# ------------------------------
def encode_query(model, query: str):
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb.astype("float32")

    # normalize for cosine similarity
    q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    return q_emb


# ------------------------------
# SEARCH FAISS
# ------------------------------
def search(index, q_emb, top_k=5):
    similarities, indices = index.search(q_emb, top_k)
    return similarities[0], indices[0]


# ------------------------------
# MAIN FUNCTION
# ------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    index, metadata, model = load_resources()

    print(f"\n🔎 Query: {args.query}")
    q_emb = encode_query(model, args.query)

    sims, idxs = search(index, q_emb, top_k=args.top_k)

    print("\n📌 Top Results:\n")
    for rank, (idx, score) in enumerate(zip(idxs, sims), start=1):
        text = metadata.iloc[idx]["text"]
        print(f"---------------------")
        print(f"[{rank}] Score: {score:.4f}")
        print(text)
        print()


if __name__ == "__main__":
    main()
