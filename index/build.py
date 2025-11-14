# index/build.py
"""
Minimal placeholder for the index builder.

Keeps the CLI contract only (arguments parsing). No indexing logic.
Usage:
    python -m index.build --config config.yaml --api_key <YOUR_KEY>
"""

from __future__ import annotations
import shutil
import argparse, json, pickle
from pathlib import Path
from typing import List, Sequence, Tuple
import faiss, numpy as np, yaml
from sklearn.feature_extraction.text import TfidfVectorizer # Kept for RM3 term extraction

from whoosh.analysis import RegexTokenizer, LowercaseFilter
from whoosh import fields, index, analysis


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="(placeholder) Build indexes from documents.jsonl"
    )
    p.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    p.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Together (or other) API key; accepted but unused in placeholder.",
    )
    return p.parse_args()

def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as fh: return yaml.safe_load(fh)

def read_documents(path: Path) -> List[dict]:
    documents: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip(): documents.append(json.loads(line))
    return documents

def compose_document_text(doc: dict) -> str:
    parts: List[str] = []
    for key in ("title", "description", "post_content", "content"):
        if value := doc.get(key, "").strip(): parts.append(value)
    return "\n".join(parts)

def build_bm25_index(corpus: Sequence[str], index_path: Path):
    """Builds and saves a Whoosh BM25 index."""
    print(f"[index.build] Building Whoosh index at {index_path}...")
    if index_path.exists():
        print("[index.build] Removing existing Whoosh index.")
        shutil.rmtree(index_path)
    index_path.mkdir(parents=True, exist_ok=True)
    

    analyzer = RegexTokenizer(r"\w+(\.?\w+)*") | LowercaseFilter()
    
    schema = fields.Schema(
        doc_index=fields.NUMERIC(stored=True, unique=True),
        content=fields.TEXT(analyzer=analyzer, phrase=False)
    )
    
    ix = index.create_in(index_path, schema)
    writer = ix.writer(limitmb=256) # Use a larger buffer
    
    print(f"[index.build] Adding {len(corpus)} documents to Whoosh...")
    for i, doc_text in enumerate(corpus):
        if i % 10000 == 0 and i > 0:
            print(f"[index.build] ... {i} documents indexed")
        writer.add_document(doc_index=i, content=doc_text)
    
    print("[index.build] Committing Whoosh index...")
    writer.commit()
    print(f"[index.build] Whoosh index built with {ix.doc_count()} documents.")

def build_dense_index(embeddings_path: Path) -> Tuple[faiss.Index, List[str], np.ndarray]:
    """Loads embeddings and builds a FAISS index."""
    print(f"[index.build] Loading embeddings from {embeddings_path}")
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    data = np.load(embeddings_path, allow_pickle=True)
    embedding_ids = list(data["ids"])
    embeddings = data["embeddings"].astype("float32")
    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print(f"[index.build] Built FAISS index with {index.ntotal} vectors.")
    return index, embedding_ids, embeddings

def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    data_cfg = config["data"]; index_cfg = config["index"]
    documents_path = Path(data_cfg["documents_path"])
    embeddings_path = Path(data_cfg["embeddings_path"])
    output_dir = Path(index_cfg["output_dir"])
    ensure_directory(output_dir)

    print(f"[index.build] Loading documents from {documents_path}")
    documents = read_documents(documents_path)
    doc_ids = [doc["id"] for doc in documents]
    corpus = [compose_document_text(doc) for doc in documents]

    # Sparse (BM25) Indexing 
    # Define the path for the Whoosh index directory
    bm25_index_path = output_dir / "whoosh_bm25_index"
    # Build the index on disk at that path
    build_bm25_index(corpus, bm25_index_path)
    
    with (output_dir / "doc_ids.json").open("w") as f: json.dump(doc_ids, f)
    print(f"[index.build] Wrote sparse Whoosh index to {bm25_index_path}")

    # Dense (FAISS) Indexing 
    if embeddings_path.exists():
        faiss_index, faiss_ids, embeddings = build_dense_index(embeddings_path)
        faiss.write_index(faiss_index, str(Path(index_cfg["faiss_index_path"])))
        with Path(index_cfg["faiss_ids_path"]).open("w") as f: json.dump(faiss_ids, f)
        print(f"[index.build] Wrote dense FAISS index to {output_dir}")
    else:
        print(f"[index.build] Embeddings path not found, skipping dense index.")
    print("[index.build] Done")



if __name__ == "__main__":
    main()
