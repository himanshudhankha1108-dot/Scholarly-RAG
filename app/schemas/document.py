from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field

class SectionCategory(str, Enum):
    ABSTRACT = "Abstract"
    INTRODUCTION = "Introduction"
    RELATED_WORK = "Related_Work"
    METHODOLOGY = "Methodology"
    DATASETS_EXPERIMENTS = "Datasets_and_Experiments"
    RESULTS_FINDINGS = "Results_and_Findings"
    LIMITATIONS_FUTURE = "Limitations_and_Future_Work"
    CONCLUSION = "Conclusion"
    OTHER = "Other"

class ElementType(str, Enum):
    PROSE = "prose"           # Text paragraphs + inline LaTeX formulas
    TABLE = "table"           # Atomic Markdown table + LLM summary
    FIGURE = "figure"         # Atomic Figure caption + Vision LLM description

class PaperElement(BaseModel):
    element_id: str = Field(..., description="Unique ID e.g., P1_p4_el12")
    paper_id: str = Field(..., description="Short identifier e.g., P1")
    paper_title: str
    element_type: ElementType
    raw_section_heading: str
    canonical_section: SectionCategory
    page_no: int
    content: str = Field(..., description="Clean Markdown prose, LaTeX, or Markdown Table")
    searchable_summary: Optional[str] = Field(
        None,
        description="For Tables/Figures: Natural language summary used by BGE-M3 during search"
    )
    image_path: Optional[str] = Field(None, description="Local path to cropped figure if FIGURE")

class ParsedPaper(BaseModel):
    paper_id: str
    file_hash: str
    file_name: str
    title: str
    total_pages: int
    elements: List[PaperElement]

class ParentChunk(BaseModel):
    parent_id: str = Field(..., description="Unique Parent ID e.g., P1_par_14")
    paper_id: str
    paper_title: str
    element_type: ElementType
    canonical_section: SectionCategory
    raw_section_heading: str
    page_no: int
    full_content: str = Field(..., description="Full section prose or full Markdown Table passed to LLM")
    image_path: Optional[str] = None

class ChildChunk(BaseModel):
    child_id: str = Field(..., description="Unique Child ID e.g., P1_par_14_ch_2")
    parent_id: str
    paper_id: str
    paper_title: str
    element_type: ElementType
    canonical_section: SectionCategory
    raw_section_heading: str
    page_no: int
    text_to_embed: str = Field(..., description="Contextual Header + 220-token passage embedded by BGE-M3")

class SubQuery(BaseModel):
    query_text: str = Field(..., description="Targeted search query")
    paper_id: Optional[str] = Field(None, description="Specific paper_id filter e.g. P1, P2")
    target_sections: Optional[List[str]] = Field(
        None, description="Optional canonical section filters e.g. ['Methodology', 'Limitations_and_Future_Work']"
    )

class QueryPlan(BaseModel):
    is_comparative: bool = Field(..., description="True if comparing or synthesizing across multiple papers")
    sub_queries: List[SubQuery]

class RetrievedPassage(BaseModel):
    parent_id: str
    paper_id: str
    paper_title: str
    canonical_section: str
    raw_section_heading: str
    page_no: int
    element_type: str
    full_content: str
    rerank_score: float
    image_path: Optional[str] = None

class CitationEvidence(BaseModel):
    citation_id: str = Field(..., description="Parent chunk ID e.g., P1_p4_par5")
    paper_id: str
    paper_title: str
    page_no: int
    canonical_section: str
    raw_section_heading: str
    element_type: str
    verbatim_passage: str = Field(..., description="Exact supporting passage from the paper")
    image_path: Optional[str] = None
    file_name: Optional[str] = None

class GroundedAnswerResponse(BaseModel):
    query: str
    is_comparative: bool
    synthesized_answer: str = Field(..., description="Markdown answer with inline [CITE: parent_id] badges")
    citations: List[CitationEvidence] = Field(..., description="Verified supporting passages mapped deterministically")

class PaperMatrixRow(BaseModel):
    paper_id: str
    paper_title: str
    methodology: str
    datasets: str
    key_findings: str
    limitations: str