import os, time, argparse, re
import numpy as np
import pandas as pd

from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "tinyshakespeare.txt")

def cosine(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))

def build_index(nodes, embed_model):
    storage = StorageContext.from_defaults(vector_store=SimpleVectorStore())
    try:
        return VectorStoreIndex.from_nodes(
            nodes, storage_context=storage, embed_model=embed_model, show_progress=True
        )
    except AttributeError:
        return VectorStoreIndex(
            nodes, storage_context=storage, embed_model=embed_model
        )

def chunk_stats(nodes):
    if not nodes: return 0, 0.0
    lens = [len(n.get_content()) for n in nodes]
    return len(lens), float(np.mean(lens))

def retrieve_and_report(name, index, embed_model, query, k, n_nodes, avg_len):
    q_vec = np.array(embed_model.get_text_embedding(query), dtype=np.float32)
    print(f"\n=== {name} ===")
    print(f"Query embed dim: {q_vec.shape[0]}")
    print(f"Query embed first 8: {np.round(q_vec[:8], 6).tolist()}")

    retriever = index.as_retriever(similarity_top_k=k)
    t0 = time.perf_counter()
    results = retriever.retrieve(query)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    rows, doc_vecs = [], []
    for rank, r in enumerate(results, 1):
        content = r.node.get_content()
        d_vec = np.array(embed_model.get_text_embedding(content), dtype=np.float32)
        doc_vecs.append(d_vec)
        rows.append({
            "rank": rank,
            "store_score": None if getattr(r, "score", None) is None else round(float(r.score), 4),
            "cosine_sim": round(cosine(q_vec, d_vec), 4),
            "chunk_len": len(content),
            "preview": content[:160].replace("\n", " "),
        })

    docs_mat = np.vstack(doc_vecs) if doc_vecs else np.zeros((0, q_vec.shape[0]))
    print(f"Query vector shape: {q_vec.shape}")
    print(f"Document vectors shape: {docs_mat.shape}")
    print(pd.DataFrame(rows, columns=["rank","store_score","cosine_sim","chunk_len","preview"]).to_string(index=False))

    cos_vals = [r["cosine_sim"] for r in rows]
    summary = {
        "technique": name,
        "top1_cosine": max(cos_vals) if cos_vals else float("nan"),
        "mean@k_cosine": float(np.mean(cos_vals)) if cos_vals else float("nan"),
        "#chunks": n_nodes,
        "avg_chunk_len": round(avg_len, 1),
        "retrieval_ms": round(latency_ms, 1),
    }
    print("\nSummary:")
    print(pd.DataFrame([summary]).to_string(index=False))
    return summary

def main(args):
    text = open(DATA_PATH, "r", encoding="utf-8").read()
    if args.strip_speakers:
        text = re.sub(r"(?m)^[A-Z][A-Z' .-]{1,20}:\s*", "", text)

    embed = HuggingFaceEmbedding(model_name=args.model, device="cpu")
    Settings.embed_model = embed

    splitter = SemanticSplitterNodeParser.from_defaults(
        embed_model=embed,
        buffer_size=args.buffer,
        breakpoint_percentile_threshold=args.percentile
    )
    nodes = splitter.get_nodes_from_documents([Document(text=text)])
    n_nodes, avg_len = chunk_stats(nodes)

    index = build_index(nodes, embed)

    name = f"SemanticSplitter (buf={args.buffer}, p={args.percentile}, strip={args.strip_speakers}, model={args.model.split('/')[-1]})"
    retrieve_and_report(name, index, embed, args.query, args.k, n_nodes, avg_len)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="Who are the two feuding houses?")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--buffer", type=int, default=2, help="SemanticSplitter buffer size")
    ap.add_argument("--percentile", type=int, default=90, help="Breakpoint percentile threshold")
    ap.add_argument("--strip_speakers", action="store_true")
    args = ap.parse_args()
    main(args)
