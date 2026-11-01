import json
import re
from pathlib import Path
from typing import Dict, List, Optional
from app.config import DATA_DIR, PARENT_STORE_DIR, RAW_PDF_DIR, settings
from app.retrieval.reranker import MultiPaperRetriever
from app.schemas.document import (
    CitationEvidence,
    GroundedAnswerResponse,
    PaperMatrixRow,
    RetrievedPassage,
)

REGISTRY_FILE = DATA_DIR / "papers_registry.json"


class CitationSynthesisEngine:
    def __init__(self):
        self.retriever = MultiPaperRetriever()

    def _get_registry(self) -> Dict[str, dict]:
        if REGISTRY_FILE.exists():
            try:
                return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _call_llm(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        try:
            if settings.EXECUTION_MODE == "HYBRID_CLOUD" and settings.GROQ_API_KEY:
                from groq import Groq
                client = Groq(api_key=settings.GROQ_API_KEY)
                kwargs = {
                    "model": settings.SYNTHESIS_LLM_CLOUD,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 1800,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content.strip()
            else:
                import ollama
                resp = ollama.chat(
                    model=settings.SYNTHESIS_LLM_LOCAL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return resp["message"]["content"].strip()
        except Exception as e:
            return f"Error during LLM synthesis: {str(e)}"

    @staticmethod
    def _build_evidence_context(passages: List[RetrievedPassage]) -> str:
        blocks = []
        for p in passages:
            block = (
                f"=== [SOURCE_ID: {p.parent_id}] ===\n"
                f"Paper ID: {p.paper_id} | Title: {p.paper_title}\n"
                f"Page: {p.page_no} | Section: {p.canonical_section} ({p.raw_section_heading}) | Type: {p.element_type}\n"
                f"Passage Content:\n{p.full_content}\n"
            )
            blocks.append(block)
        return "\n\n".join(blocks)

    def _resolve_passage(
        self,
        paper_id: str,
        page_no: Optional[int],
        raw_cid: str,
        passage_map: Dict[str, RetrievedPassage],
        registry: Dict[str, dict],
    ) -> Optional[CitationEvidence]:
        file_name = registry.get(paper_id, {}).get("file_name", "")

        # 1. Exact match in retrieved passages
        if raw_cid in passage_map:
            p = passage_map[raw_cid]
            return CitationEvidence(
                citation_id=p.parent_id,
                paper_id=p.paper_id,
                paper_title=p.paper_title,
                page_no=p.page_no,
                canonical_section=p.canonical_section,
                raw_section_heading=p.raw_section_heading,
                element_type=p.element_type,
                verbatim_passage=p.full_content,
                image_path=p.image_path,
                file_name=file_name,
            )

        # 2. Prefix / partial match in retrieved passages
        for par_id, p in passage_map.items():
            if par_id.startswith(raw_cid) or raw_cid.startswith(par_id):
                return CitationEvidence(
                    citation_id=p.parent_id,
                    paper_id=p.paper_id,
                    paper_title=p.paper_title,
                    page_no=p.page_no,
                    canonical_section=p.canonical_section,
                    raw_section_heading=p.raw_section_heading,
                    element_type=p.element_type,
                    verbatim_passage=p.full_content,
                    image_path=p.image_path,
                    file_name=file_name,
                )

        # 3. Match paper_id and page_no from retrieved passages
        if page_no is not None:
            for p in passage_map.values():
                if p.paper_id == paper_id and p.page_no == page_no:
                    return CitationEvidence(
                        citation_id=p.parent_id,
                        paper_id=p.paper_id,
                        paper_title=p.paper_title,
                        page_no=p.page_no,
                        canonical_section=p.canonical_section,
                        raw_section_heading=p.raw_section_heading,
                        element_type=p.element_type,
                        verbatim_passage=p.full_content,
                        image_path=p.image_path,
                        file_name=file_name,
                    )

            # 4. Fallback to Disk Parent Store (e.g. data/parent_store/P2_parents.json)
            parent_store_file = PARENT_STORE_DIR / f"{paper_id}_parents.json"
            if parent_store_file.exists():
                try:
                    parents_data = json.loads(parent_store_file.read_text(encoding="utf-8"))
                    for par_id, p_info in parents_data.items():
                        if p_info.get("page_no") == page_no:
                            return CitationEvidence(
                                citation_id=par_id,
                                paper_id=paper_id,
                                paper_title=p_info.get("paper_title", registry.get(paper_id, {}).get("title", "")),
                                page_no=page_no,
                                canonical_section=p_info.get("canonical_section", "Methodology"),
                                raw_section_heading=p_info.get("raw_section_heading", ""),
                                element_type=p_info.get("element_type", "prose"),
                                verbatim_passage=p_info.get("full_content", ""),
                                image_path=p_info.get("image_path"),
                                file_name=file_name,
                            )
                except Exception:
                    pass

        # 5. Fallback: Any passage from this paper in retrieved passages
        for p in passage_map.values():
            if p.paper_id == paper_id:
                return CitationEvidence(
                    citation_id=p.parent_id,
                    paper_id=p.paper_id,
                    paper_title=p.paper_title,
                    page_no=p.page_no,
                    canonical_section=p.canonical_section,
                    raw_section_heading=p.raw_section_heading,
                    element_type=p.element_type,
                    verbatim_passage=p.full_content,
                    image_path=p.image_path,
                    file_name=file_name,
                )

        return None

    def answer_question(
        self,
        query: str,
        available_papers: Dict[str, str],
        top_k: int = 6,
        history: Optional[List[dict]] = None,
    ) -> GroundedAnswerResponse:
        if not available_papers:
            return GroundedAnswerResponse(
                query=query,
                is_comparative=False,
                synthesized_answer="No academic papers have been indexed yet. Please upload at least one PDF first.",
                citations=[],
            )

        plan = self.retriever.router.build_query_plan(query, available_papers)
        passages = self.retriever.retrieve(query, available_papers, top_k=top_k)

        if not passages:
            return GroundedAnswerResponse(
                query=query,
                is_comparative=plan.is_comparative,
                synthesized_answer="Insufficient evidence found in the uploaded papers to answer this question.",
                citations=[],
            )

        registry = self._get_registry()
        context_str = self._build_evidence_context(passages)
        passage_map: Dict[str, RetrievedPassage] = {p.parent_id: p for p in passages}

        system_prompt = (
            "You are a rigorous Academic Research Assistant. You MUST answer the user's question ONLY using the "
            "provided retrieved evidence passages.\n"
            "STRICT CITATION RULES:\n"
            "1. Every single claim, metric, dataset, methodology, or limitation MUST be followed immediately "
            "by an inline citation tag using the exact SOURCE_ID in this format: [CITE: SOURCE_ID] "
            "(for example: [CITE: P1_p4_par5] or [CITE: P2_p12_par47]).\n"
            "2. If multiple papers are compared, you MUST draw evidence from ALL relevant papers (e.g. P1 AND P2) "
            "and cite both papers explicitly.\n"
            "3. Format all mathematical equations cleanly using standard LaTeX: use $$ ... $$ on separate lines for standalone block formulas, and $ ... $ for inline variables and expressions.\n"
            "4. Never invent citations or extrapolate beyond the provided text."
        )

        history_context = ""
        if history and len(history) > 0:
            history_context = "\nCONVERSATION HISTORY:\n"
            for msg in history[-4:]:
                r_name = "User" if msg.get("role") == "user" else "Assistant"
                history_context += f"{r_name}: {msg.get('content')}\n"
            history_context += "\n"

        user_prompt = (
            f"{history_context}"
            f"RESEARCH QUESTION:\n{query}\n\n"
            f"RETRIEVED EVIDENCE PASSAGES:\n{context_str}\n\n"
            "Provide a comprehensive, evidence-backed response with strict [CITE: SOURCE_ID] inline citations:"
        )

        raw_answer = self._call_llm(system_prompt, user_prompt, json_mode=False)

        # Deterministic Citation Resolution
        # 1. Collect all [CITE: ...] or 【CITE: ...】 tags
        raw_citations: List[Dict] = []
        for match in re.finditer(r"[\[【]CITE:\s*([A-Za-z0-9_]+)\s*[\]】]", raw_answer):
            cid = match.group(1).strip()
            # Extract paper_id and page_no if available
            m_parts = re.match(r"(P\d+)(?:_p(\d+))?", cid)
            pid = m_parts.group(1) if m_parts else "P1"
            pg = int(m_parts.group(2)) if (m_parts and m_parts.group(2)) else None
            raw_citations.append({"match_str": match.group(0), "cid": cid, "pid": pid, "page": pg})

        # 2. Also detect raw (P1, p.3) or P2, p.12 citations that LLM sometimes outputs
        for match in re.finditer(r"(?:\[|\()?(P\d+)[,\s]+p\.?\s*(\d+)(?:\]|\))?", raw_answer):
            full_match = match.group(0)
            # Avoid re-matching already formatted badges
            if "**[" in full_match:
                continue
            pid = match.group(1)
            pg = int(match.group(2))
            cid = f"{pid}_p{pg}"
            raw_citations.append({"match_str": full_match, "cid": cid, "pid": pid, "page": pg})

        verified_citations: List[CitationEvidence] = []
        seen_citation_keys = set()

        for item in raw_citations:
            cid = item["cid"]
            match_str = item["match_str"]
            evidence = self._resolve_passage(item["pid"], item["page"], cid, passage_map, registry)
            if evidence:
                evidence_key = f"{evidence.paper_id}_p{evidence.page_no}"
                if evidence_key not in seen_citation_keys:
                    seen_citation_keys.add(evidence_key)
                    verified_citations.append(evidence)
                    card_idx = len(verified_citations)
                else:
                    # Find existing card index
                    card_idx = next(i for i, c in enumerate(verified_citations, 1) if f"{c.paper_id}_p{c.page_no}" == evidence_key)

                readable_badge = f" **[{card_idx}: {evidence.paper_id}, p.{evidence.page_no}]**"
                raw_answer = raw_answer.replace(match_str, readable_badge)

        # Fallback 1: If no citations matched, attach top retrieved passages
        if not verified_citations:
            for p in passages[:3]:
                fname = registry.get(p.paper_id, {}).get("file_name", "")
                verified_citations.append(
                    CitationEvidence(
                        citation_id=p.parent_id,
                        paper_id=p.paper_id,
                        paper_title=p.paper_title,
                        page_no=p.page_no,
                        canonical_section=p.canonical_section,
                        raw_section_heading=p.raw_section_heading,
                        element_type=p.element_type,
                        verbatim_passage=p.full_content,
                        image_path=p.image_path,
                        file_name=fname,
                    )
                )

        # Fallback 2: Ensure ALL papers in comparative query have evidence
        if plan.is_comparative and len(available_papers) > 1:
            covered_papers = {c.paper_id for c in verified_citations}
            for pid in available_papers.keys():
                if pid not in covered_papers:
                    # Find top passage from this missing paper
                    for p in passages:
                        if p.paper_id == pid:
                            fname = registry.get(p.paper_id, {}).get("file_name", "")
                            verified_citations.append(
                                CitationEvidence(
                                    citation_id=p.parent_id,
                                    paper_id=p.paper_id,
                                    paper_title=p.paper_title,
                                    page_no=p.page_no,
                                    canonical_section=p.canonical_section,
                                    raw_section_heading=p.raw_section_heading,
                                    element_type=p.element_type,
                                    verbatim_passage=p.full_content,
                                    image_path=p.image_path,
                                    file_name=fname,
                                )
                            )
                            covered_papers.add(pid)
                            break

        # Final cleanup: Replace any stray [CITE: ...] or 【CITE: ...】 with clean badge
        def clean_stray_cites(m):
            raw_cid = m.group(1).strip()
            parts = raw_cid.split("_")
            label = raw_cid
            if len(parts) >= 2:
                label = f"{parts[0]}, {parts[1].replace('p', 'p.')}"
            return f" **[{label}]**"

        raw_answer = re.sub(r"[\[【]CITE:\s*([A-Za-z0-9_]+)\s*[\]】]", clean_stray_cites, raw_answer)

        return GroundedAnswerResponse(
            query=query,
            is_comparative=plan.is_comparative,
            synthesized_answer=raw_answer,
            citations=verified_citations,
        )

    def generate_literature_matrix(self, available_papers: Dict[str, str]) -> List[PaperMatrixRow]:
        """Generates a structured Literature Review Comparison Matrix across all uploaded papers."""
        rows: List[PaperMatrixRow] = []
        for pid, title in available_papers.items():
            single_paper_map = {pid: title}
            passages = self.retriever.retrieve(
                "Core methodology architecture datasets benchmarks experimental results accuracy and limitations",
                single_paper_map,
                top_k=6,
            )
            context_str = self._build_evidence_context(passages)
            sys_prompt = (
                "Extract a concise academic profile of this paper strictly from the provided passages. "
                "Include page numbers in brackets (e.g. [p.4]) wherever possible. "
                "Return ONLY valid JSON with keys: 'methodology', 'datasets', 'key_findings', 'limitations'."
            )
            usr_prompt = f"Paper: {title} ({pid})\n\nPassages:\n{context_str}"
            resp_text = self._call_llm(sys_prompt, usr_prompt, json_mode=True)
            try:
                data = json.loads(resp_text)
            except Exception:
                data = {}
            rows.append(
                PaperMatrixRow(
                    paper_id=pid,
                    paper_title=title,
                    methodology=data.get("methodology", "Not explicitly detailed in top retrieved sections."),
                    datasets=data.get("datasets", "Not explicitly detailed."),
                    key_findings=data.get("key_findings", "Not explicitly detailed."),
                    limitations=data.get("limitations", "Not explicitly detailed."),
                )
            )
        return rows