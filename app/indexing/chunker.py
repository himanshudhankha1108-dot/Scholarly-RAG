import json
from typing import Dict, List, Tuple
from app.config import PARENT_STORE_DIR
from app.schemas.document import (
    ChildChunk,
    ElementType,
    PaperElement,
    ParentChunk,
    ParsedPaper,
)


class ElementAwareChunker:
    def __init__(self, parent_max_words: int = 650, child_max_words: int = 170, child_overlap_words: int = 35):
        self.parent_max_words = parent_max_words
        self.child_max_words = child_max_words
        self.child_overlap_words = child_overlap_words

    @staticmethod
    def _format_contextual_header(paper_title: str, section: str, raw_heading: str, page_no: int) -> str:
        return f"[Paper: {paper_title} | Section: {section} ({raw_heading}) | Page: {page_no}]\n"

    def _split_words_with_overlap(self, text: str, max_words: int, overlap: int) -> List[str]:
        words = text.split()
        if len(words) <= max_words:
            return [text]
        chunks = []
        step = max(1, max_words - overlap)
        for i in range(0, len(words), step):
            chunk_words = words[i : i + max_words]
            if not chunk_words:
                break
            chunks.append(" ".join(chunk_words))
            if i + max_words >= len(words):
                break
        return chunks

    def chunk_paper(self, paper: ParsedPaper) -> Tuple[List[ParentChunk], List[ChildChunk]]:
        parent_chunks: List[ParentChunk] = []
        child_chunks: List[ChildChunk] = []
        parent_counter = 1

        for el in paper.elements:
            header = self._format_contextual_header(
                paper.title, el.canonical_section.value, el.raw_section_heading, el.page_no
            )

            # 1. ATOMIC ELEMENTS: Tables and Figures are NEVER split
            if el.element_type in (ElementType.TABLE, ElementType.FIGURE):
                parent_id = f"{paper.paper_id}_p{el.page_no}_par{parent_counter}"
                parent_counter += 1

                full_content = el.content
                if el.searchable_summary and el.element_type == ElementType.TABLE:
                    full_content = f"**Table Summary:** {el.searchable_summary}\n\n{el.content}"

                parent_chunks.append(
                    ParentChunk(
                        parent_id=parent_id,
                        paper_id=paper.paper_id,
                        paper_title=paper.title,
                        element_type=el.element_type,
                        canonical_section=el.canonical_section,
                        raw_section_heading=el.raw_section_heading,
                        page_no=el.page_no,
                        full_content=full_content,
                        image_path=el.image_path,
                    )
                )

                # For embedding, use the dense searchable summary + raw table/figure content
                search_body = f"{el.searchable_summary or ''}\n{el.content[:800]}".strip()
                child_chunks.append(
                    ChildChunk(
                        child_id=f"{parent_id}_ch1",
                        parent_id=parent_id,
                        paper_id=paper.paper_id,
                        paper_title=paper.title,
                        element_type=el.element_type,
                        canonical_section=el.canonical_section,
                        raw_section_heading=el.raw_section_heading,
                        page_no=el.page_no,
                        text_to_embed=f"{header}{search_body}",
                    )
                )

            # 2. PROSE & FORMULAS: Hierarchical Parent -> Child Splitting
            else:
                parent_passages = self._split_words_with_overlap(
                    el.content, self.parent_max_words, overlap=50
                )
                for p_text in parent_passages:
                    parent_id = f"{paper.paper_id}_p{el.page_no}_par{parent_counter}"
                    parent_counter += 1

                    parent_chunks.append(
                        ParentChunk(
                            parent_id=parent_id,
                            paper_id=paper.paper_id,
                            paper_title=paper.title,
                            element_type=ElementType.PROSE,
                            canonical_section=el.canonical_section,
                            raw_section_heading=el.raw_section_heading,
                            page_no=el.page_no,
                            full_content=p_text,
                        )
                    )

                    sub_passages = self._split_words_with_overlap(
                        p_text, self.child_max_words, self.child_overlap_words
                    )
                    for idx, c_text in enumerate(sub_passages, start=1):
                        child_chunks.append(
                            ChildChunk(
                                child_id=f"{parent_id}_ch{idx}",
                                parent_id=parent_id,
                                paper_id=paper.paper_id,
                                paper_title=paper.title,
                                element_type=ElementType.PROSE,
                                canonical_section=el.canonical_section,
                                raw_section_heading=el.raw_section_heading,
                                page_no=el.page_no,
                                text_to_embed=f"{header}{c_text}",
                            )
                        )

        # Persist Parent Chunks to fast local JSON store for O(1) lookup during synthesis
        self.save_parents(paper.paper_id, parent_chunks)
        return parent_chunks, child_chunks

    @staticmethod
    def save_parents(paper_id: str, parents: List[ParentChunk]) -> None:
        store_file = PARENT_STORE_DIR / f"{paper_id}_parents.json"
        payload: Dict[str, dict] = {p.parent_id: p.model_dump() for p in parents}
        store_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def load_parent(paper_id: str, parent_id: str) -> ParentChunk:
        store_file = PARENT_STORE_DIR / f"{paper_id}_parents.json"
        data = json.loads(store_file.read_text(encoding="utf-8"))
        return ParentChunk(**data[parent_id])