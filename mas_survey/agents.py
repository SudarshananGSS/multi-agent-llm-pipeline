# mas_survey/agents.py
from __future__ import annotations
import json, re, asyncio
from dataclasses import dataclass
from typing import Dict, List, Any, Sequence, Tuple
import numpy as np
import together

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from index.build import compose_document_text

from whoosh.qparser import QueryParser, OrGroup
from whoosh.scoring import BM25F

@dataclass
class RetrievedDocument:
    doc_id: str; score: float; text: str; metadata: Dict[str, Any]

class QueryPlannerAgent:
    def __init__(self, api_key: str | None, model: str, max_queries: int = 8):
        self._client = together.AsyncClient(api_key=api_key) if api_key else None
        self._model = model
        self.max_queries = max_queries

    async def plan(self, q: str, opts: Sequence[str]) -> List[str]:
        if not self._client:
            base = q.strip()
            queries = [base] if base else []
            for opt in opts:
                if o := opt.strip(): queries.append(f"{base} {o}" if base else o)
            return list(dict.fromkeys(queries))[:self.max_queries]

        prompt = (f"Generate {self.max_queries} diverse, neutral search queries for Reddit to find opinions on the following survey question. Cover all options. Respond with a JSON object: {{\"queries\": [\"query1\", ...]}}.\n\n"
                  f"Question: {q}\nOptions: {json.dumps(list(opts))}\n\nJSON Response:")
        try:
            res = await self._client.chat.completions.create(model=self._model, messages=[{"role": "user", "content": prompt}], max_tokens=512, temperature=0.5, response_format={"type": "json_object"})
            data = json.loads(res.choices[0].message.content)
            queries = data.get("queries", [])
            queries.insert(0, q)
            return list(dict.fromkeys(queries))
        except Exception: return await self.plan(q, opts) # Fallback

class HybridRetrieverAgent:
    def __init__(self, *, bm25_index, sparse_doc_ids, faiss_index, faiss_doc_ids, doc_lookup, embeddings, depth, rrf_k):
        self._bm25_index = bm25_index; self._sparse_doc_ids = list(sparse_doc_ids)
        self._faiss_index = faiss_index; self._faiss_doc_ids = list(faiss_doc_ids) if faiss_doc_ids else []
        self._doc_lookup = doc_lookup; self._depth = depth; self._rrf_k = rrf_k
        self._embeddings = embeddings

        if self._embeddings is not None:
            E = np.asarray(self._embeddings, dtype=np.float32)
            E = np.nan_to_num(E, posinf=0.0, neginf=0.0)          # remove NaN/Inf
            norms = np.linalg.norm(E, axis=1, keepdims=True)
            np.divide(E, np.maximum(norms, 1e-12), out=E)         # safe L2-normalization
            self._embeddings = E
            
        self._doc_id_to_emb_idx = {doc_id: i for i, doc_id in enumerate(self._faiss_doc_ids)}

        # Whoosh parser and scoring 
        self._bm25_scoring = BM25F()
        self._whoosh_parser = QueryParser("content", self._bm25_index.schema, group=OrGroup)

    def retrieve(self, queries: Sequence[str], query_embedding: np.ndarray | None) -> List[RetrievedDocument]:
        sparse_ranks = self._sparse_retrieve(queries)
        dense_ranks = self._dense_retrieve(query_embedding)
        fused = self._hybrid_fusion(sparse_ranks, dense_ranks)
        
        candidate_ids = sorted(fused, key=fused.get, reverse=True)[:self._depth * 2]
        selected_ids = self._apply_mmr(candidate_ids, fused)
        
        results = []
        for doc_id in selected_ids[:self._depth]:
            if rec := self._doc_lookup.get(doc_id):
                text = compose_document_text(rec)
                snippet = re.sub(r'\s+', ' ', text)[:700].rsplit(' ', 1)[0] + "..."
                meta = {"title": rec.get("title"), "source": rec.get("source"), "url": rec.get("url")}
                results.append(RetrievedDocument(doc_id, fused.get(doc_id, 0.0), snippet, meta))
        return results

    def _sparse_retrieve(self, queries: Sequence[str]) -> Dict[str, int]:
        """
        1. Run each query separately.
        2. Sum the BM25 scores for documents that appear in multiple query results.
        3. Rank the documents by the aggregated score.
        """
        aggregated_scores: Dict[str, float] = {}
        
        try:
            with self._bm25_index.searcher(weighting=self._bm25_scoring) as s:
                for q in queries:
                    if not q.strip():
                        continue
                    
                    try:
                        # Parse one query at a time. The parser will
                        # lowercase and tokenize using StandardAnalyzer.
                        parsed_query = self._whoosh_parser.parse(q)
                    except Exception:
                        # Skip bad queries (e.g., all stop words)
                        continue 
                    
                    # Search for the top_n docs for *this* query
                    results = s.search(parsed_query, limit=self._depth)
                    
                    for hit in results:
                        # 'doc_index' is the stored field from our schema
                        original_index = hit['doc_index']
                        doc_id = self._sparse_doc_ids[original_index]
                        
                        # Add this doc's score to the aggregate map
                        aggregated_scores[doc_id] = aggregated_scores.get(doc_id, 0.0) + hit.score
        
        except Exception as e:
            print(f"Whoosh search failed during aggregation: {e}")
            return {}

        if not aggregated_scores:
            return {}

        # Sort all retrieved documents by their aggregated score
        sorted_docs = sorted(aggregated_scores.items(), key=lambda item: item[1], reverse=True)
        
        # Get the top 'self._depth' from the aggregated list
        top_n_docs = sorted_docs[:self._depth]
        
        # Convert to the final {doc_id: rank} map, as expected by _hybrid_fusion
        return {doc_id: rank for rank, (doc_id, _) in enumerate(top_n_docs)}
    
    def _dense_retrieve(self, q_emb: np.ndarray | None) -> Dict[str, int]:
        if self._faiss_index and q_emb is not None and q_emb.any():
            _, indices = self._faiss_index.search(q_emb, self._depth)
            return {self._faiss_doc_ids[i]: r for r, i in enumerate(indices[0]) if i < len(self._faiss_doc_ids)}
        return {}

    def _hybrid_fusion(self, *rankings: Dict[str, int]) -> Dict[str, float]:
        fused = {}
        for rank_map in rankings:
            if not rank_map: continue
            for doc_id, rank in rank_map.items():
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self._rrf_k + rank + 1)
        return fused

    def _apply_mmr(self, doc_ids: List[str], scores: Dict[str, float], lambda_val: float = 0.8) -> List[str]:
        if self._embeddings is None or not doc_ids: return doc_ids
        candidate_indices = [self._doc_id_to_emb_idx[doc_id] for doc_id in doc_ids if doc_id in self._doc_id_to_emb_idx]
        if not candidate_indices: return doc_ids
        selected_indices = []
        while len(selected_indices) < self._depth and candidate_indices:
            best_score, best_idx = -float('inf'), -1
            for idx in candidate_indices:
                relevance = scores.get(self._faiss_doc_ids[idx], 0.0)
                
                sim_to_selected = 0.0
                if selected_indices:
                    # Clean & normalize v (cheap for a single vector)
                    v = self._embeddings[idx].astype(np.float32, copy=False)
                    v = np.nan_to_num(v, posinf=0.0, neginf=0.0)
                    v_norm = np.linalg.norm(v)

                    if v_norm > 0.0 and np.isfinite(v_norm):
                        v = v / v_norm

                        S = self._embeddings[selected_indices].astype(np.float32, copy=False)
                        S = np.nan_to_num(S, posinf=0.0, neginf=0.0)
                        S_norms = np.linalg.norm(S, axis=1, keepdims=True)
                        S = np.divide(S, np.maximum(S_norms, 1e-12))
                        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                            sims = S @ v  # cosine == dot for unit vectors
                        sim_to_selected = float(np.max(sims)) if (sims.size and np.all(np.isfinite(sims))) else 0.0
                    else:
                        sim_to_selected = 0.0

                mmr_score = lambda_val * relevance - (1 - lambda_val) * sim_to_selected
                if mmr_score > best_score: best_score, best_idx = mmr_score, idx
            if best_idx != -1:
                selected_indices.append(best_idx)
                candidate_indices.remove(best_idx)
        return [self._faiss_doc_ids[i] for i in selected_indices]

class RerankerAgent:
    def __init__(self, api_key: str | None, model: str):
        self._client = together.AsyncClient(api_key=api_key) if api_key else None; self._model = model

    async def rerank(self, question: str, docs: List[RetrievedDocument]) -> List[RetrievedDocument]:
        if not self._client or not docs: return docs
        tasks = [self._score_doc(question, doc) for doc in docs]
        scores = await asyncio.gather(*tasks)
        for doc, score in zip(docs, scores): doc.score = score
        docs.sort(key=lambda x: x.score, reverse=True)
        return docs

    async def _score_doc(self, question: str, doc: RetrievedDocument) -> float:
        prompt = (f"Score the relevance of the document to the question from 0.0 to 1.0. A high score indicates direct opinions. Respond with a single float.\n\n"
                  f"Question: {question}\nDocument: {doc.text}\n\nRelevance Score:")
        try:
            res = await self._client.chat.completions.create(model=self._model, messages=[{"role": "user", "content": prompt}], max_tokens=5, temperature=0.0)
            return float(res.choices[0].message.content.strip())
        except Exception: return 0.0

class StanceClassificationAgent:
    def __init__(self, api_key: str | None, model: str):
        self._client = together.AsyncClient(api_key=api_key) if api_key else None
        self._model = model

    async def classify(self, question: str, options: Sequence[str], doc: RetrievedDocument) -> str:
        if not self._client: return "Neutral"
        
        # This prompt frames the task as a "forced choice" to minimize "Neutral" outputs.
        prompt = (
            f"You are a survey analyst. Your task is to classify which single survey option the document best supports, even if it's not a perfect match. "
            f"You must make a choice from the provided options. Only use 'Neutral' as an absolute last resort if the document is completely off-topic.\n\n"
            f"Question: {question}\n\n"
            f"Options: {json.dumps(list(options))}\n\n"
            f"Document: {doc.text}\n\n"
            f"Best Fit Option:"
        )
        res = await self._client.chat.completions.create(model=self._model, messages=[{"role": "user", "content": prompt}], max_tokens=50, temperature=0.0)
        choice = res.choices[0].message.content.strip()
        
        # Use a more robust matching logic that ignores case
        for opt in options:
            if opt.lower() in choice.lower():
                return opt
        return "Neutral"

class CalibrationAgent:
    def __init__(self, api_key: str | None, model: str):
        self._client = together.AsyncClient(api_key=api_key) if api_key else None
        self._model = model

    async def calibrate(self, question: str, options: Sequence[str], vote_counts: Dict[str, int]) -> np.ndarray:
        if not self._client: return self._fallback(options, vote_counts)
        
        # This prompt encourages the LLM to "sharpen" the distribution and be more decisive.
        prompt = (
            f"You are a confident survey data analyst. Your task is to transform raw vote counts into a final, decisive probability distribution. "
            f"Amplify the signal from the votes—if there is a clear winner, the final distribution should reflect that strongly. "
            f"Redistribute 'Neutral' votes to the most likely options. "
            f"Respond with a JSON object where keys are the exact option strings and values are probabilities summing to 1.0.\n\n"
            f"Question: {question}\n\n"
            f"Vote Counts: {json.dumps(vote_counts)}\n\n"
            f"JSON Response:"
        )
        try:
            res = await self._client.chat.completions.create(model=self._model, messages=[{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0, response_format={"type": "json_object"})
            data = json.loads(res.choices[0].message.content)
            probs = np.array([float(data.get(opt, 0.0)) for opt in options])
            # Final normalization as a safeguard
            return probs / probs.sum() if probs.sum() > 0 else self._fallback(options, vote_counts)
        except Exception: 
            return self._fallback(options, vote_counts)

    def _fallback(self, options: Sequence[str], vote_counts: Dict[str, int]) -> np.ndarray:
        scores = np.array([float(vote_counts.get(opt, 0)) for opt in options])
        if scores.sum() == 0: scores = np.ones(len(options))
        return scores / scores.sum()

class SupportBuilder: 
    def __init__(self, supports_k: int, corpus_order: Sequence[str]):
        self._supports_k = supports_k; self._corpus_order = list(corpus_order)
    def build(self, retrieved: Sequence[RetrievedDocument], classified_supports: Sequence[str]) -> List[str]:
        seen = set(); supports = []
        def append(doc_id):
            if doc_id and doc_id not in seen:
                seen.add(doc_id); supports.append(doc_id)
        for doc_id in classified_supports: append(doc_id)
        for doc in retrieved:
            if len(supports) >= self._supports_k: break
            append(doc.doc_id)
        idx = 0
        while len(supports) < self._supports_k and idx < len(self._corpus_order):
            append(self._corpus_order[idx]); idx += 1
        return supports[:self._supports_k]

class MASOrchestrator:
    def __init__(self, *, bm25_index, sparse_doc_ids, faiss_index, faiss_doc_ids, embeddings, doc_lookup, api_key, llm_model, retrieval_depth, hybrid_rrf_k, classification_top_k, **kwargs):
        self._planner = QueryPlannerAgent(api_key, llm_model)
        self._retriever = HybridRetrieverAgent(bm25_index=bm25_index, sparse_doc_ids=sparse_doc_ids, faiss_index=faiss_index, faiss_doc_ids=faiss_doc_ids, doc_lookup=doc_lookup, embeddings=embeddings, depth=retrieval_depth, rrf_k=hybrid_rrf_k)
        self._reranker = RerankerAgent(api_key, llm_model)
        self._classifier = StanceClassificationAgent(api_key, llm_model)
        self._calibrator = CalibrationAgent(api_key, llm_model)
        self._support_builder = SupportBuilder(kwargs['supports_k'], sparse_doc_ids)
        self._classification_top_k = classification_top_k
        self._llm_semaphore = asyncio.Semaphore(10) # Limit concurrency

    async def _classify_with_retry(self, question: str, options: Sequence[str], doc: RetrievedDocument, max_retries=3):
        for attempt in range(max_retries):
            try:
                async with self._llm_semaphore:
                    return await self._classifier.classify(question, options, doc)
            except Exception as e:
                if attempt == max_retries - 1: return "Neutral"
                await asyncio.sleep(2 ** attempt)

    async def process_question(self, question: str, options: Sequence[str], query_embedding: np.ndarray | None) -> Tuple[np.ndarray, List[str]]:
        initial_queries = await self._planner.plan(question, options)
        
        # RM3-style Pseudo-Relevance Feedback
        initial_ranks = self._retriever._sparse_retrieve(initial_queries)
        top_doc_ids = [doc_id for doc_id, _ in sorted(initial_ranks.items(), key=lambda item: item[1])[:10]]
        if top_doc_ids:
            top_docs_text = " ".join([compose_document_text(self._retriever._doc_lookup.get(doc_id, {})) for doc_id in top_doc_ids])
            feedback_vectoriser = TfidfVectorizer(stop_words='english', max_features=5)
            try:
                feedback_vectoriser.fit([top_docs_text])
                expansion_terms = feedback_vectoriser.get_feature_names_out()
                for term in expansion_terms: initial_queries.append(f"{question} {term}")
            except ValueError: pass # Handles case with no features

        retrieved_docs = self._retriever.retrieve(list(dict.fromkeys(initial_queries)), query_embedding)
        reranked_docs = await self._reranker.rerank(question, retrieved_docs)
        
        docs_to_classify = reranked_docs[:self._classification_top_k]
        classification_tasks = [self._classify_with_retry(question, options, doc) for doc in docs_to_classify]
        stances = await asyncio.gather(*classification_tasks)

        vote_counts = {opt: 0 for opt in options}; vote_counts["Neutral"] = 0
        classified_supports = []
        for doc, stance in zip(docs_to_classify, stances):
            if stance in vote_counts:
                vote_counts[stance] += 1
                if stance != "Neutral": classified_supports.append(doc.doc_id)
        
        distribution = await self._calibrator.calibrate(question, options, vote_counts)
        supports = self._support_builder.build(reranked_docs, classified_supports)
        return distribution, supports