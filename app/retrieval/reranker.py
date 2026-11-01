from typing import Dict, List, Optional
from flashrank import Ranker, RerankRequest

from app.indexing.chunker import ElementAwareChunker
from app.indexing.vector_store import HybridVectorStore
from app.retrieval.router import MultiPaperQueryRouter
from app.schemas.document import ParentChunk, RetrievedPassage


class MultiPaperRetriever:
    _flash_ranker: Optional[Ranker] = None

    def __init__(self, use_heavy_reranker: bool = False):
        self.vector_store = HybridVectorStore()
        self.router = MultiPaperQueryRouter()
        self.use_heavy_reranker = use_heavy_reranker

        if MultiPaperRetriever._flash_ranker is None:
            # 34MB ultra-fast Cross-Encoder Reranker (downloads in 1 second)
            MultiPaperRetriever._flash_ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
        self.ranker = MultiPaperRetriever._flash_ranker

    def _expand_to_unique_parents(self, child_hits: List[Dict]) -> List[ParentChunk]:
        seen_parent_ids = set()
        parents: List[ParentChunk] = []
        for hit in child_hits:
            pid = hit["paper_id"]
            par_id = hit["parent_id"]
            if par_id in seen_parent_ids:
                continue
            seen_parent_ids.add(par_id)
            try:
                parent_obj = ElementAwareChunker.load_parent(pid, par_id)
                parents.append(parent_obj)
            except Exception:
                continue
        return parents

    def _rerank_parents(self, query: str, parents: List[ParentChunk], top_k: int) -> List[RetrievedPassage]:
        if not parents:
            return []

        passages_payload = [
            {
                "id": p.parent_id,
                "text": f"[{p.paper_title} | {p.canonical_section.value}] {p.full_content[:1200]}",
                "meta": p.model_dump(),
            }
            for p in parents
        ]

        rerank_req = RerankRequest(query=query, passages=passages_payload)
        scored_results = self.ranker.rerank(rerank_req)

        final_passages: List[RetrievedPassage] = []
        for res in scored_results[:top_k]:
            meta = res["meta"]
            final_passages.append(
                RetrievedPassage(
                    parent_id=meta["parent_id"],
                    paper_id=meta["paper_id"],
                    paper_title=meta["paper_title"],
                    canonical_section=meta["canonical_section"],
                    raw_section_heading=meta["raw_section_heading"],
                    page_no=meta["page_no"],
                    element_type=meta["element_type"],
                    full_content=meta["full_content"],
                    rerank_score=float(res["score"]),
                    image_path=meta.get("image_path"),
                )
            )
        return final_passages

    def retrieve(
        self,
        query: str,
        available_papers: Dict[str, str],
        top_k: int = 6,
    ) -> List[RetrievedPassage]:
        """
        Executes full Multi-Paper Plan -> Hybrid Qdrant Search -> Parent Expansion -> Cross-Encoder Reranking.
        """
        plan = self.router.build_query_plan(query, available_papers)

        # If comparative across multiple papers, enforce balanced representation per paper
        if plan.is_comparative and len(plan.sub_queries) > 1:
            per_paper_quota = max(2, top_k // len(plan.sub_queries))
            balanced_passages: List[RetrievedPassage] = []

            for sq in plan.sub_queries:
                # 1. Try with strict section filter first
                hits = self.vector_store.hybrid_search(
                    query=sq.query_text,
                    paper_id=sq.paper_id,
                    sections=sq.target_sections,
                    top_k=8,
                )
                # 2. Fallback to unfiltered paper search if section filter was too narrow
                if len(hits) < 2 and sq.target_sections:
                    hits.extend(
                        self.vector_store.hybrid_search(
                            query=sq.query_text,
                            paper_id=sq.paper_id,
                            sections=None,
                            top_k=8,
                        )
                    )
                parents = self._expand_to_unique_parents(hits)
                reranked = self._rerank_parents(sq.query_text, parents, top_k=per_paper_quota)
                balanced_passages.extend(reranked)

            # Sort combined balanced pool by rerank score
            balanced_passages.sort(key=lambda x: x.rerank_score, reverse=True)
            return balanced_passages

        # Single-paper or general query flow
        sq = plan.sub_queries[0]
        hits = self.vector_store.hybrid_search(
            query=sq.query_text,
            paper_id=sq.paper_id,
            sections=sq.target_sections,
            top_k=12,
        )
        # Always mix in top general hits so we never miss relevant context outside guessed sections
        if sq.target_sections:
            hits.extend(
                self.vector_store.hybrid_search(
                    query=sq.query_text,
                    paper_id=sq.paper_id,
                    sections=None,
                    top_k=8,
                )
            )
        parents = self._expand_to_unique_parents(hits)
        return self._rerank_parents(query, parents, top_k=top_k)