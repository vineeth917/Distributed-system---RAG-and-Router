# semantic_window_pipeline.py
import os, time, argparse, re
import numpy as np
import pandas as pd
import torch

from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def pick_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"

def build_index(nodes, embed_model):
    storage = StorageContext.from_defaults(vector_store=SimpleVectorStore())
    try:
        return VectorStoreIndex.from_nodes(
            nodes, storage_context=storage, embed_model=embed_model  # show_progress can be omitted for speed
        )
    except AttributeError:
        return VectorStoreIndex(
            nodes, storage_context=storage, embed_model=embed_model
        )

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "tinyshakespeare.txt")

def cosine(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))

def main(args):
    text = open(DATA_PATH, "r", encoding="utf-8").read()

    if args.strip_speakers:
        text = re.sub(r"(?m)^[A-Z][A-Z' .-]{1,20}:\s*", "", text)

    doc = Document(text=text, metadata={"source": "tiny_shakespeare"})

    device = pick_device()
    embed = HuggingFaceEmbedding(model_name=args.model, device=device, embed_batch_size=args.batch)
    Settings.embed_model = embed

    parser = SentenceWindowNodeParser.from_defaults(
        window_size=args.window,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    nodes = parser.get_nodes_from_documents([doc])

    # NEW: limit nodes for faster dev runs
    if args.max_nodes and len(nodes) > args.max_nodes:
        nodes = nodes[:args.max_nodes]

    # NEW: optionally concatenate the window into the node text so embeddings see the context
    if args.embed_window:
        for n in nodes:
            win = n.metadata.get("window", "")
            n.text = (n.get_content() + "\n" + win).strip()

    n_chunks = len(nodes)
    avg_len = float(np.mean([len(n.get_content()) for n in nodes])) if n_chunks else 0.0

    index = build_index(nodes, embed)

    # Query embedding
    q_vec = np.array(embed.get_text_embedding(args.query), dtype=np.float32)
    print(
        f"\n=== SentenceWindow (±{args.window}) | model={args.model} | strip_speakers={args.strip_speakers} "
        f"| embed_window={args.embed_window} | device={device} | batch={args.batch} | max_nodes={args.max_nodes} ==="
    )
    print(f"Query embed dim: {q_vec.shape[0]}")
    print(f"Query embed first 8: {np.round(q_vec[:8], 6).tolist()}")

    retriever = index.as_retriever(similarity_top_k=args.k)
    t0 = time.perf_counter()
    results = retriever.retrieve(args.query)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    rows, doc_vecs = [], []
    for rank, r in enumerate(results, 1):
        content = r.node.get_content()
        d_vec = np.array(embed.get_text_embedding(content), dtype=np.float32)
        doc_vecs.append(d_vec)
        rows.append({
            "rank": rank,
            "store_score": None if getattr(r, "score", None) is None else round(float(r.score), 4),
            "cosine_sim": round(cosine(q_vec, d_vec), 4),
            "chunk_len": len(content),
            "preview": content[:160].replace("\n", " ")
        })

    docs_mat = np.vstack(doc_vecs) if doc_vecs else np.zeros((0, q_vec.shape[0]))
    print(f"Query vector shape: {q_vec.shape}")
    print(f"Document vectors shape: {docs_mat.shape}")
    print(pd.DataFrame(rows, columns=["rank","store_score","cosine_sim","chunk_len","preview"]).to_string(index=False))

    cos_vals = [r["cosine_sim"] for r in rows]
    summary = {
        "technique": f"SentenceWindow (±{args.window})",
        "top1_cosine": max(cos_vals) if cos_vals else float("nan"),
        "mean@k_cosine": float(np.mean(cos_vals)) if cos_vals else float("nan"),
        "#chunks": n_chunks,
        "avg_chunk_len": round(avg_len, 1),
        "retrieval_ms": round(latency_ms, 1),
    }
    print("\nSummary:")
    print(pd.DataFrame([summary]).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="Who are the two feuding houses?")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--window", type=int, default=5, help="Sentence window size (neighbors on each side)")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="HF sentence embedding model")
    ap.add_argument("--strip_speakers", action="store_true", help="Strip 'NAME:' speaker tags to reduce noise")
    ap.add_argument("--embed_window", action="store_true", help="Concatenate window text into node before embedding")
    # NEW speed knobs:
    ap.add_argument("--max_nodes", type=int, default=0, help="Limit number of nodes for faster dev runs (0 = no limit)")
    ap.add_argument("--batch", type=int, default=128, help="Embedding batch size")
    args = ap.parse_args()
    main(args)
