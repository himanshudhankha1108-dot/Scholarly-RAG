import json
import re
from typing import Dict, List, Optional
from app.config import settings
from app.schemas.document import QueryPlan, SectionCategory, SubQuery

COMPARATIVE_KEYWORDS = [
    r"\bcompare\b", r"\bcomparison\b", r"\bdifference", r"\bdiffer\b",
    r"\bversus\b", r"\bvs\.?\b", r"\bacross\b", r"\bboth\b",
    r"\ball papers\b", r"\brelationship", r"\bcontrast\b", r"\bsimilarit"
]

SECTION_HINTS = {
    SectionCategory.METHODOLOGY.value: [
        r"\bmethod", r"\barchitecture\b", r"\bapproach\b", r"\bframework\b", r"\bhow does\b", r"\balgorithm\b"
    ],
    SectionCategory.DATASETS_EXPERIMENTS.value: [
        r"\bdataset", r"\bbenchmark", r"\bhyperparameter", r"\btraining\b", r"\bsetup\b", r"\bcorpus\b"
    ],
    SectionCategory.RESULTS_FINDINGS.value: [
        r"\bresult", r"\bfinding", r"\baccuracy\b", r"\bf1\b", r"\bbleu\b", r"\bmetric", r"\bperformance\b", r"\bscore"
    ],
    SectionCategory.LIMITATIONS_FUTURE.value: [
        r"\blimitation", r"\bshortcoming", r"\bweakness", r"\bfuture work\b", r"\bdrawback", r"\bchallenge"
    ],
}


class MultiPaperQueryRouter:
    @staticmethod
    def detect_section_Hints(query: str) -> Optional[List[str]]:
        q_lower = query.lower()
        matched_sections = []
        for section_val, patterns in SECTION_HINTS.items():
            if any(re.search(p, q_lower) for p in patterns):
                matched_sections.append(section_val)
        return matched_sections if matched_sections else None

    @staticmethod
    def is_comparative_heuristic(query: str, available_papers: Dict[str, str]) -> bool:
        if len(available_papers) <= 1:
            return False
        q_lower = query.lower()
        if any(re.search(p, q_lower) for p in COMPARATIVE_KEYWORDS):
            return True
        # Check if multiple paper IDs (e.g., P1, P2) are explicitly mentioned
        mentioned_ids = [pid for pid in available_papers.keys() if re.search(rf"\b{pid.lower()}\b", q_lower)]
        return len(mentioned_ids) > 1

    def build_query_plan(self, query: str, available_papers: Dict[str, str]) -> QueryPlan:
        """
        available_papers: Dict mapping paper_id -> paper_title (e.g. {'P1': 'Attention Is All You Need', 'P2': 'BERT'})
        """
        section_filters = self.detect_section_Hints(query)
        is_comp = self.is_comparative_heuristic(query, available_papers)

        # Case 1: Single paper uploaded OR single-paper specific query
        if not is_comp:
            # Check if a specific paper_id was mentioned in the query
            target_pid = None
            for pid in available_papers.keys():
                if re.search(rf"\b{pid.lower()}\b", query.lower()):
                    target_pid = pid
                    break

            # If only 1 paper is in the workspace, bind directly to it
            if len(available_papers) == 1 and target_pid is None:
                target_pid = list(available_papers.keys())[0]

            return QueryPlan(
                is_comparative=False,
                sub_queries=[
                    SubQuery(
                        query_text=query,
                        paper_id=target_pid,
                        target_sections=section_filters,
                    )
                ],
            )

        # Case 2: Multi-Paper Comparative / Synthesis Query
        # Decompose query per paper to guarantee 100% Source Parity (zero volume bias!)
        sub_queries: List[SubQuery] = []
        try:
            if settings.EXECUTION_MODE == "HYBRID_CLOUD" and settings.GROQ_API_KEY:
                from groq import Groq
                client = Groq(api_key=settings.GROQ_API_KEY)
                papers_desc = "\n".join([f"- {pid}: {title}" for pid, title in available_papers.items()])
                prompt = (
                    f"User Question: {query}\n"
                    f"Available Papers:\n{papers_desc}\n\n"
                    "Rewrite the user question into one focused search query per relevant paper so we can retrieve "
                    "supporting evidence from each paper fairly. Return ONLY valid JSON in this exact format:\n"
                    '{"sub_queries": [{"paper_id": "P1", "query_text": "..."}, {"paper_id": "P2", "query_text": "..."}]}'
                )
                resp = client.chat.completions.create(
                    model=settings.FAST_LLM_CLOUD,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=300,
                )
                parsed = json.loads(resp.choices[0].message.content)
                for sq in parsed.get("sub_queries", []):
                    pid = sq.get("paper_id")
                    if pid in available_papers:
                        sub_queries.append(
                            SubQuery(
                                query_text=sq.get("query_text", query),
                                paper_id=pid,
                                target_sections=section_filters,
                            )
                        )
        except Exception:
            pass

        # Deterministic Fallback: Ensure EVERY paper in available_papers gets a balanced sub-query
        if not sub_queries:
            for pid, title in available_papers.items():
                sub_queries.append(
                    SubQuery(
                        query_text=f"{query} ({title})",
                        paper_id=pid,
                        target_sections=section_filters,
                    )
                )

        return QueryPlan(is_comparative=True, sub_queries=sub_queries)