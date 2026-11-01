import json
from pathlib import Path
from typing import Dict, List
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import BASE_DIR, DATA_DIR, FIGURES_DIR, RAW_PDF_DIR, settings
from app.indexing.chunker import ElementAwareChunker
from app.indexing.vector_store import HybridVectorStore
from app.ingestion.parser import AcademicPDFParser
from app.schemas.document import GroundedAnswerResponse, PaperMatrixRow
from app.synthesis.citation_engine import CitationSynthesisEngine

REGISTRY_FILE = DATA_DIR / "papers_registry.json"
FRONTEND_DIR = BASE_DIR / "frontend"


class ScholarlyRAGService:
    def __init__(self):
        self.parser = AcademicPDFParser()
        self.chunker = ElementAwareChunker()
        self.vector_store = HybridVectorStore()
        self.engine = CitationSynthesisEngine()

    def get_registry(self) -> Dict[str, dict]:
        if REGISTRY_FILE.exists():
            return json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
        return {}

    def save_registry(self, reg: Dict[str, dict]) -> None:
        REGISTRY_FILE.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    def ingest_pdf(self, pdf_path: Path) -> dict:
        registry = self.get_registry()
        for pid, info in registry.items():
            if info["file_name"] == pdf_path.name:
                return info

        paper_id = f"P{len(registry) + 1}"
        parsed = self.parser.parse_pdf(pdf_path, paper_id=paper_id)
        parents, children = self.chunker.chunk_paper(parsed)
        self.vector_store.index_child_chunks(children)

        paper_info = {
            "paper_id": paper_id,
            "title": parsed.title,
            "file_name": pdf_path.name,
            "total_pages": parsed.total_pages,
            "num_elements": len(parsed.elements),
            "num_parents": len(parents),
            "num_children": len(children),
        }
        registry[paper_id] = paper_info
        self.save_registry(registry)
        return paper_info

    def get_available_papers_map(self) -> Dict[str, str]:
        reg = self.get_registry()
        return {pid: info["title"] for pid, info in reg.items()}


app = FastAPI(title="ScholarlyRAG Studio API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve extracted figures and raw PDFs for inline page viewing
app.mount("/api/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
app.mount("/api/pdfs", StaticFiles(directory=str(RAW_PDF_DIR)), name="pdfs")

rag_service = ScholarlyRAGService()


class QueryRequest(BaseModel):
    query: str
    top_k: int = 6
    history: Optional[List[dict]] = None


@app.get("/api/status")
def get_status():
    return {
        "mode": settings.EXECUTION_MODE,
        "device": settings.DEVICE,
        "papers": rag_service.get_registry(),
    }


@app.post("/api/upload")
async def upload_paper(file: UploadFile = File(...)):
    dest = RAW_PDF_DIR / file.filename
    dest.write_bytes(await file.read())
    info = rag_service.ingest_pdf(dest)
    return {"status": "indexed", "paper": info, "papers": rag_service.get_registry()}


@app.post("/api/index-sample")
def index_sample_paper():
    sample_path = RAW_PDF_DIR / "sample.pdf"
    if not sample_path.exists():
        return {"error": "sample.pdf not found in data/raw_pdfs/"}
    info = rag_service.ingest_pdf(sample_path)
    return {"status": "indexed", "paper": info, "papers": rag_service.get_registry()}


@app.post("/api/ask", response_model=GroundedAnswerResponse)
def ask_question(req: QueryRequest):
    papers_map = rag_service.get_available_papers_map()
    return rag_service.engine.answer_question(
        req.query, papers_map, top_k=req.top_k, history=req.history
    )


@app.get("/api/matrix", response_model=List[PaperMatrixRow])
def get_comparison_matrix():
    papers_map = rag_service.get_available_papers_map()
    return rag_service.engine.generate_literature_matrix(papers_map)


@app.get("/")
def serve_spa():
    return FileResponse(
        FRONTEND_DIR / "index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
    )
