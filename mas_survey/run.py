# mas_survey/run.py
"""
Minimal placeholder for the MAS runner (two arguments only).

CLI:
    python -m mas_survey.run --config config.yaml --api_key <YOUR_KEY>
"""

from __future__ import annotations
import argparse, asyncio, csv, json
from pathlib import Path
from typing import Dict, List, Tuple
import faiss, numpy as np, yaml
from tqdm.asyncio import tqdm_asyncio
import together
from index.build import read_documents
from mas_survey.agents import MASOrchestrator

from whoosh.index import open_dir

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="(placeholder) Run MAS pipeline")
    p.add_argument("--config", type=str, default="config.yaml",
                   help="Path to config.yaml (default: config.yaml)")
    p.add_argument("--api_key", type=str, default=None,
                   help="API key (accepted but unused in placeholder).")
    return p.parse_args()

def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh: return yaml.safe_load(fh)

def load_questions(paths: List[str] | str) -> Dict[str, dict]:
    """Loads questions from one or multiple JSON files."""
    all_questions = {}
    if isinstance(paths, str):
        paths = [paths] 
        
    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            print(f"Warning: Question file not found at {path}, skipping.")
            continue
        with path.open("r", encoding="utf-8") as fh:
            try:
                data = json.load(fh)
                all_questions.update(data) # Merge dictionaries
            except json.JSONDecodeError as e:
                print(f"Error reading JSON from {path}: {e}")
    if not all_questions:
        raise ValueError("No questions loaded. Check 'questions_path' in config.")
    return all_questions

def load_sparse_artifacts(index_dir: Path) -> Tuple[object, List[str]]:
    """Loads Whoosh index and document IDs."""
    whoosh_index_path = str(index_dir / "whoosh_bm25_index")
    try:
        # Open the Whoosh index directory
        bm25_index = open_dir(whoosh_index_path)
    except Exception as e:
        print(f"Failed to open Whoosh index at {whoosh_index_path}: {e}")
        print("Please run 'python -m index.build --config config.yaml'")
        raise
    
    # Load the doc_ids list, which maps Whoosh results back to string IDs
    with (index_dir / "doc_ids.json").open("r") as f: doc_ids = json.load(f)
    return bm25_index, doc_ids

def load_dense_artifacts(config: dict) -> Tuple[faiss.Index | None, List[str] | None, np.ndarray | None]:
    index_cfg = config.get("index", {})
    index_path = Path(index_cfg.get("faiss_index_path"))
    ids_path = Path(index_cfg.get("faiss_ids_path"))
    embed_path = Path(config.get("data", {}).get("embeddings_path"))

    if not all([index_path.exists(), ids_path.exists(), embed_path.exists()]):
        print("[mas_survey.run] Dense index or embedding artifacts not found, proceeding with sparse-only.")
        return None, None, None
        
    index = faiss.read_index(str(index_path))
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    
    # Ensure embeddings are loaded for MMR, even if FAISS index exists
    data = np.load(embed_path, allow_pickle=True)
    
    # Align embeddings with the faiss_ids order
    embed_id_map = {doc_id: i for i, doc_id in enumerate(data["ids"])}
    indices_to_keep = [embed_id_map[doc_id] for doc_id in ids if doc_id in embed_id_map]
    embeddings = data["embeddings"][indices_to_keep].astype("float32")
    
    return index, ids, embeddings

def ensure_output_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

async def get_query_embedding(client: together.AsyncClient | None, text: str, model: str) -> np.ndarray | None:
    if not client: return None
    try:
        res = await client.embeddings.create(input=[text], model=model)
        embedding = np.array(res.data[0].embedding, dtype='float32').reshape(1, -1)
        faiss.normalize_L2(embedding)
        return embedding
    except Exception as e:
        print(f"Failed to get query embedding: {e}")
        return None

async def process_question_wrapper(orchestrator: MASOrchestrator, q_text: str, payload: dict, client: together.AsyncClient | None, emb_model: str):
    options = list(payload.get("distribution", {}).keys())
    if not options: raise ValueError(f"Question '{q_text}' missing options.")
    
    query_embedding = await get_query_embedding(client, q_text, emb_model)
    probs, supports = await orchestrator.process_question(q_text, options, query_embedding)
    
    dist = {opt: float(p) for opt, p in zip(options, probs)}
    return q_text, dist, supports

async def main() -> None:
    args = parse_args()
    print(f"[mas_survey.run] config={args.config}  api_key={'<provided>' if args.api_key else '<none>'}")
    config = load_config(Path(args.config))
    if seed := config.get("seed"): np.random.seed(seed)

    data_cfg = config["data"]; index_cfg = config["index"]; run_cfg = config["run"]
    
    bm25_index, sparse_doc_ids = load_sparse_artifacts(Path(index_cfg["output_dir"]))
    faiss_index, faiss_doc_ids, embeddings = load_dense_artifacts(config)
    
    documents = read_documents(Path(data_cfg["documents_path"]))
    doc_lookup = {doc["id"]: doc for doc in documents if doc.get("id")}
    questions = load_questions(data_cfg["questions_path"])
    client = together.AsyncClient(api_key=args.api_key) if args.api_key else None
    
    # Explicitly pass the required arguments from the config dictionary
    orchestrator = MASOrchestrator(
        bm25_index=bm25_index, 
        sparse_doc_ids=sparse_doc_ids,
        faiss_index=faiss_index, 
        faiss_doc_ids=faiss_doc_ids, 
        embeddings=embeddings,
        doc_lookup=doc_lookup, 
        api_key=args.api_key,
        llm_model=run_cfg['llm_model'],
        retrieval_depth=run_cfg['retrieval_depth'],
        hybrid_rrf_k=run_cfg['hybrid_rrf_k'],
        classification_top_k=run_cfg['classification_top_k'],
        supports_k=run_cfg['supports_k']
    )

    tasks = [process_question_wrapper(orchestrator, q, p, client, run_cfg["embedding_model"]) for q, p in questions.items()]
    results = await tqdm_asyncio.gather(*tasks, desc="Processing questions")

    output_csv = Path(run_cfg["output_csv"])
    ensure_output_directory(output_csv)
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["question", "distribution", "supports"])
        for q_text, dist, supports in results:
            writer.writerow([q_text, json.dumps(dist, ensure_ascii=False), json.dumps(supports, ensure_ascii=False)])
    
    print(f"[mas_survey.run] Submission written to {output_csv}")

if __name__ == "__main__":
    asyncio.run(main())
