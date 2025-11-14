# run_intrinsic_eval.py
"""
This script compares two retrieval variants and two classifier variants:
1.  IR: Hybrid (Sparse+Dense) vs. Sparse-Only. Metric: Precision@10.
2.  LLM: "Forced Choice" prompt vs. "Neutral-Allowed" prompt. Metric: Accuracy.

Usage (from the project's root directory):
    python run_intrinsic_eval.py --config config.yaml --api_key <YOUR_KEY>
"""

from __future__ import annotations
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Sequence
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import together
import faiss
from whoosh.index import open_dir

# Import necessary components from your project files
try:
    from mas_survey.run import (
        load_config,
        load_sparse_artifacts,
        load_dense_artifacts,
        get_query_embedding
    )
    from index.build import read_documents, compose_document_text
    from mas_survey.agents import (
        HybridRetrieverAgent,
        StanceClassificationAgent,
        RetrievedDocument
    )
except ImportError as e:
    print("Error: Could not import from your project files.")
    print(f"Please ensure this script is in the root directory. Details: {e}")
    exit(1)

# Variant 2 (Neutral-Allowed) Classifier
class StanceClassificationAgentV2(StanceClassificationAgent):
    """A variant of the agent that uses a 'Neutral-Allowed' prompt."""
    async def classify(self, question: str, options: Sequence[str], doc: RetrievedDocument) -> str:
        if not self._client: return "Neutral"
        prompt = (
            f"You are a survey analyst. Classify which single survey option the document best supports. "
            f"If the document is off-topic, irrelevant, or does not express a clear opinion on the question, respond with 'Neutral'.\n\n"
            f"Question: {question}\n\n"
            f"Options: {json.dumps(list(options))}\n\n"
            f"Document: {doc.text}\n\n"
            f"Best Fit Option:"
        )
        try:
            res = await self._client.chat.completions.create(
                model=self._model, messages=[{"role": "user", "content": prompt}], max_tokens=50, temperature=0.0
            )
            choice = res.choices[0].message.content.strip()
            for opt in options:
                if opt.lower() in choice.lower(): return opt
            return "Neutral"
        except Exception: return "Neutral"

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Intrinsic Evaluations for MAS Survey")
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--api_key", type=str, required=True)
    p.add_argument("--ir_probe_set", type=str, default="data/ir_probe_set_15.jsonl")
    p.add_argument("--classifier_probe_set", type=str, default="data/classifier_probe_set_15.jsonl")
    return p.parse_args()

def load_jsonl(path: Path) -> List[dict]:
    """Loads a .jsonl file."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def calculate_p10(results: List[RetrievedDocument], labels: Dict[str, int]) -> float:
    """Calculates Precision@10."""
    if not results: return 0.0
    top_10_ids = [doc.doc_id for doc in results[:10]]
    relevant_found = sum(1 for doc_id in top_10_ids if labels.get(doc_id, 0) == 1)
    return relevant_found / 10.0

async def run_ir_evaluation(retriever: HybridRetrieverAgent, client: together.AsyncClient, emb_model: str, probe_set_path: Path):
    """Runs the IR Multi-Variant experiment (C3.1)."""
    print("\nRunning Intrinsic Evaluation: [IR Multi-Variant (C3.1)]")
    try:
        probe_data = load_jsonl(probe_set_path)
    except FileNotFoundError:
        print(f"Error: IR Probe set not found at {probe_set_path}. Exiting.")
        return

    questions_to_judgments = defaultdict(list)
    for item in probe_data:
        questions_to_judgments[item['question']].append(item)

    print(f"Found {len(questions_to_judgments)} unique question(s) in the IR probe set.")
    scores_v1_hybrid, scores_v2_sparse = [], []
    
    for i, (question, judgments) in enumerate(questions_to_judgments.items()):
        labels = {j["doc_id"]: j["gold_label"] for j in judgments}
        
        q_emb = await get_query_embedding(client, question, emb_model)
        results_v1 = retriever.retrieve(queries=[question], query_embedding=q_emb)
        results_v2 = retriever.retrieve(queries=[question], query_embedding=None)

        p10_v1 = calculate_p10(results_v1, labels)
        p10_v2 = calculate_p10(results_v2, labels)
        
        scores_v1_hybrid.append(p10_v1)
        scores_v2_sparse.append(p10_v2)
        print(f"  Q{i+1:02d} | V1 (Hybrid) P@10: {p10_v1:.2f} | V2 (Sparse) P@10: {p10_v2:.2f}")

    avg_p10_v1 = np.mean(scores_v1_hybrid) if scores_v1_hybrid else 0.0
    avg_p10_v2 = np.mean(scores_v2_sparse) if scores_v2_sparse else 0.0
    
    print("-" * 65)
    print(f"Average P@10 (V1 - Hybrid):     {avg_p10_v1:.4f}")
    print(f"Average P@10 (V2 - Sparse-Only): {avg_p10_v2:.4f}")
    print("[IR Evaluation Complete]")

async def run_classifier_evaluation(
    classifier_v1: StanceClassificationAgent,
    classifier_v2: StanceClassificationAgentV2,
    doc_lookup: Dict[str, dict],
    probe_set_path: Path
):
    """Runs the LLM Multi-Variant experiment (C2.1)."""
    print("\n Running Intrinsic Evaluation: [LLM Multi-Variant (C2.1)]")
    try:
        probe_set = load_jsonl(probe_set_path)
    except FileNotFoundError:
        print(f"Error: Classifier Probe set not found at {probe_set_path}. Exiting.")
        return

    tasks_v1, tasks_v2, manual_labels = [], [], []
    
    for item in probe_set:
        doc_id = item["doc_id"]
        if doc_id not in doc_lookup:
            print(f"  Warning: doc_id '{doc_id}' from probe set not found in corpus. Skipping.")
            continue
            
        full_text = compose_document_text(doc_lookup[doc_id])
        doc = RetrievedDocument(doc_id=doc_id, score=0.0, text=full_text, metadata={})
        manual_labels.append(item["gold_stance"])
        tasks_v1.append(classifier_v1.classify(item["question"], item["options"], doc))
        tasks_v2.append(classifier_v2.classify(item["question"], item["options"], doc))

    print(f"Running {len(tasks_v1) * 2} classifications...")
    results_v1 = await asyncio.gather(*tasks_v1)
    results_v2 = await asyncio.gather(*tasks_v2)

    correct_v1 = sum(1 for pred, gold in zip(results_v1, manual_labels) if pred == gold)
    correct_v2 = sum(1 for pred, gold in zip(results_v2, manual_labels) if pred == gold)
    
    total = len(manual_labels)
    acc_v1 = correct_v1 / total if total > 0 else 0.0
    acc_v2 = correct_v2 / total if total > 0 else 0.0
    
    print("-" * 65)
    print(f"Accuracy (V1 - Forced Choice):   {acc_v1:.4f} ({correct_v1}/{total})")
    print(f"Accuracy (V2 - Neutral-Allowed): {acc_v2:.4f} ({correct_v2}/{total})")
    print("[LLM Evaluation Complete]")

async def main():
    args = parse_args()
    config = load_config(Path(args.config))
    data_cfg, index_cfg, run_cfg = config["data"], config["index"], config["run"]

    print("[eval] Loading artifacts...")
    bm25_index, sparse_doc_ids = load_sparse_artifacts(Path(index_cfg["output_dir"]))
    faiss_index, faiss_doc_ids, embeddings = load_dense_artifacts(config)
    documents = read_documents(Path(data_cfg["documents_path"]))
    doc_lookup = {doc["id"]: doc for doc in documents if doc.get("id")}

    print("[eval] Initializing agents...")
    client = together.AsyncClient(api_key=args.api_key)
    retriever = HybridRetrieverAgent(
        bm25_index=bm25_index, sparse_doc_ids=sparse_doc_ids,
        faiss_index=faiss_index, faiss_doc_ids=faiss_doc_ids,
        doc_lookup=doc_lookup, embeddings=embeddings,
        depth=run_cfg['retrieval_depth'], rrf_k=run_cfg['hybrid_rrf_k']
    )
    classifier_v1 = StanceClassificationAgent(api_key=args.api_key, model=run_cfg['llm_model'])
    classifier_v2 = StanceClassificationAgentV2(api_key=args.api_key, model=run_cfg['llm_model'])

    await run_ir_evaluation(retriever, client, run_cfg["embedding_model"], Path(args.ir_probe_set))
    await run_classifier_evaluation(classifier_v1, classifier_v2, doc_lookup, Path(args.classifier_probe_set))

    print("\n[eval] All intrinsic evaluations complete.")

if __name__ == "__main__":
    asyncio.run(main())

