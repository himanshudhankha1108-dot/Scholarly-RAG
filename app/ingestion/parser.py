import base64
import hashlib
import json
from pathlib import Path
from typing import List, Optional

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import PictureItem, SectionHeaderItem, TableItem, TextItem

from app.config import FIGURES_DIR, PARSED_CACHE_DIR, settings
from app.ingestion.normalizer import normalize_section_heading
from app.schemas.document import ElementType, PaperElement, ParsedPaper, SectionCategory


class AcademicPDFParser:
    def __init__(self):
        # Configure Docling for high-precision academic layout, tables, LaTeX & OCR
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = True
        pipeline_options.table_structure_options.do_cell_matching = True
        pipeline_options.do_formula_enrichment = True
        pipeline_options.generate_picture_images = True
        pipeline_options.images_scale = 2.0

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    @staticmethod
    def compute_sha256(pdf_path: Path) -> str:
        hasher = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _summarize_table(self, markdown_table: str, section: str, paper_title: str) -> str:
        """Creates a dense searchable summary of a Markdown table (models, datasets, metrics)."""
        prompt = (
            f"Paper: {paper_title} | Section: {section}\n"
            f"Table:\n{markdown_table}\n\n"
            "Write a concise 3-sentence factual summary of this table for semantic search. "
            "Explicitly list all dataset names, model/method names, evaluation metrics (e.g., F1, Accuracy, BLEU), "
            "and key numerical findings shown."
        )
        try:
            if settings.EXECUTION_MODE == "HYBRID_CLOUD" and settings.GROQ_API_KEY:
                from groq import Groq
                client = Groq(api_key=settings.GROQ_API_KEY)
                resp = client.chat.completions.create(
                    model=settings.FAST_LLM_CLOUD,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=220,
                )
                return resp.choices[0].message.content.strip()
            else:
                import ollama
                resp = ollama.chat(
                    model=settings.FAST_LLM_LOCAL,
                    messages=[{"role": "user", "content": prompt}],
                )
                return resp["message"]["content"].strip()
        except Exception as e:
            # Fail-safe fallback: return first 400 chars of table if offline/quota hit
            return f"Table in {section} of {paper_title}: {markdown_table[:400]}"

    def _describe_figure(self, image_path: Path, caption: str, paper_title: str) -> str:
        """Uses Vision LLM (Ollama LLaVA or cloud) to convert an architecture diagram or plot into searchable text."""
        prompt = (
            f"This figure is from the academic paper '{paper_title}'. Caption: '{caption}'. "
            "Describe the architecture components, data flow, axes, or experimental trends in 4 concise bullet points."
        )
        # 1. Try local Ollama Vision (LLaVA) first
        try:
            import ollama
            resp = ollama.chat(
                model=settings.VISION_MODEL_LOCAL,
                messages=[{"role": "user", "content": prompt, "images": [str(image_path)]}],
            )
            desc = resp["message"]["content"].strip()
            if desc:
                return desc
        except Exception:
            pass

        # 2. Fallback to Cloud Vision if configured
        try:
            with open(image_path, "rb") as img_file:
                b64_img = base64.b64encode(img_file.read()).decode("utf-8")

            if settings.GROQ_API_KEY and "vision" in settings.VISION_MODEL_CLOUD.lower():
                from groq import Groq
                client = Groq(api_key=settings.GROQ_API_KEY)
                resp = client.chat.completions.create(
                    model=settings.VISION_MODEL_CLOUD,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                            ],
                        }
                    ],
                    temperature=0.0,
                    max_tokens=250,
                )
                return resp.choices[0].message.content.strip()
        except Exception:
            pass

        return f"Figure from {paper_title}: {caption}"

    def parse_pdf(self, pdf_path: Path, paper_id: str) -> ParsedPaper:
        """Parses a research PDF with SHA-256 disk caching so it never runs twice on the same file."""
        file_hash = self.compute_sha256(pdf_path)
        cache_file = PARSED_CACHE_DIR / f"{file_hash}.json"

        # 1. Check SHA-256 Cache First (Instant 0.01s Load)
        if cache_file.exists():
            print(f"[CACHE HIT] Loading pre-parsed paper from {cache_file.name}")
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            data["paper_id"] = paper_id  # Ensure current session's paper_id is bound
            return ParsedPaper(**data)

        print(f"[PARSING] Running Docling Layout, Formula & Table extraction on {pdf_path.name}...")
        conv_result = self.converter.convert(str(pdf_path))
        doc = conv_result.document

        paper_title = pdf_path.stem.replace("_", " ")
        current_heading = "Abstract"
        current_category = SectionCategory.ABSTRACT

        elements: List[PaperElement] = []
        prose_buffer: List[str] = []
        buffer_page: int = 1
        element_counter = 1

        def flush_prose_buffer():
            nonlocal element_counter, prose_buffer
            if not prose_buffer:
                return
            combined_text = "\n\n".join(prose_buffer).strip()
            if len(combined_text) > 30:
                elements.append(
                    PaperElement(
                        element_id=f"{paper_id}_p{buffer_page}_el{element_counter}",
                        paper_id=paper_id,
                        paper_title=paper_title,
                        element_type=ElementType.PROSE,
                        raw_section_heading=current_heading,
                        canonical_section=current_category,
                        page_no=buffer_page,
                        content=combined_text,
                    )
                )
                element_counter += 1
            prose_buffer = []

        # Iterate through document items in exact reading order
        for item, _level in doc.iterate_items():
            page_no = item.prov[0].page_no if item.prov else buffer_page

            # Detect Title or Section Heading
            if isinstance(item, SectionHeaderItem):
                flush_prose_buffer()
                heading_text = item.text.strip()
                if element_counter == 1 and len(heading_text) > 10 and paper_title == pdf_path.stem.replace("_", " "):
                    paper_title = heading_text
                current_heading = heading_text
                current_category = normalize_section_heading(heading_text)
                buffer_page = page_no

            # Handle Atomic Tables (Never Split!)
            elif isinstance(item, TableItem):
                flush_prose_buffer()
                md_table = item.export_to_markdown(doc=doc)
                if md_table.strip():
                    summary = self._summarize_table(md_table, current_heading, paper_title)
                    elements.append(
                        PaperElement(
                            element_id=f"{paper_id}_p{page_no}_tbl{element_counter}",
                            paper_id=paper_id,
                            paper_title=paper_title,
                            element_type=ElementType.TABLE,
                            raw_section_heading=current_heading,
                            canonical_section=current_category,
                            page_no=page_no,
                            content=md_table,
                            searchable_summary=summary,
                        )
                    )
                    element_counter += 1

            # Handle Atomic Figures / Architecture Diagrams
            elif isinstance(item, PictureItem):
                flush_prose_buffer()
                caption = item.caption_text(doc=doc) if hasattr(item, "caption_text") else ""
                img_obj = item.get_image(doc)
                img_path_str: Optional[str] = None
                vision_desc = f"Figure in {current_heading}: {caption}"

                if img_obj is not None:
                    img_file = FIGURES_DIR / f"{file_hash[:8]}_p{page_no}_fig{element_counter}.png"
                    img_obj.save(img_file, format="PNG")
                    img_path_str = str(img_file)
                    if caption or current_category in [SectionCategory.METHODOLOGY, SectionCategory.RESULTS_FINDINGS]:
                        vision_desc = self._describe_figure(img_file, caption, paper_title)

                if caption or img_path_str:
                    elements.append(
                        PaperElement(
                            element_id=f"{paper_id}_p{page_no}_fig{element_counter}",
                            paper_id=paper_id,
                            paper_title=paper_title,
                            element_type=ElementType.FIGURE,
                            raw_section_heading=current_heading,
                            canonical_section=current_category,
                            page_no=page_no,
                            content=f"**Figure Caption:** {caption}\n\n**Visual Description:** {vision_desc}",
                            searchable_summary=f"{caption} {vision_desc}",
                            image_path=img_path_str,
                        )
                    )
                    element_counter += 1

            # Handle Running Prose & Inline LaTeX Formulas
            elif isinstance(item, TextItem):
                text_val = item.text.strip()
                if not text_val:
                    continue
                if not prose_buffer:
                    buffer_page = page_no
                # If page changes mid-section, flush so page citations remain 100% exact!
                elif page_no != buffer_page:
                    flush_prose_buffer()
                    buffer_page = page_no
                prose_buffer.append(text_val)

        flush_prose_buffer()

        total_pages = len(doc.pages) if hasattr(doc, "pages") else buffer_page
        parsed_paper = ParsedPaper(
            paper_id=paper_id,
            file_hash=file_hash,
            file_name=pdf_path.name,
            title=paper_title,
            total_pages=total_pages,
            elements=elements,
        )

        # Save to SHA-256 Cache on Disk
        cache_file.write_text(parsed_paper.model_dump_json(indent=2), encoding="utf-8")
        print(f"[SUCCESS] Parsed {len(elements)} elements and cached to {cache_file.name}")
        return parsed_paper