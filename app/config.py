import os
from pathlib import Path
import torch
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Ensure all data directories exist automatically
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PARSED_CACHE_DIR = DATA_DIR / "parsed_cache"
FIGURES_DIR = DATA_DIR / "figures"
PARENT_STORE_DIR = DATA_DIR / "parent_store"
QDRANT_DB_DIR = DATA_DIR / "qdrant_db"

for folder in [RAW_PDF_DIR, PARSED_CACHE_DIR, FIGURES_DIR, PARENT_STORE_DIR, QDRANT_DB_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Hardware Detection: Automatically selects Apple Silicon 'mps' on your Mac
def get_Compute_Device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"

class Settings:
    EXECUTION_MODE: str = os.getenv("EXECUTION_MODE", "HYBRID_CLOUD")  # "HYBRID_CLOUD" or "FULL_LOCAL"
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    DEVICE: str = get_Compute_Device()

    # Step 2: Multi-Modal Enrichment Models (Tables & Figures)
    VISION_MODEL_CLOUD: str = "openai/gpt-oss-120b"       # No vision model on this key; fallback to text LLM
    VISION_MODEL_LOCAL: str = "llava"
    FAST_LLM_CLOUD: str = "openai/gpt-oss-20b"            # Fast, lightweight for table summaries
    FAST_LLM_LOCAL: str = "qwen2.5:7b-instruct"

    # Step 3 & 5: Local Embedding & Reranking Models (Runs on Mac MPS)
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

    # Step 6: Final Synthesis LLM
    SYNTHESIS_LLM_CLOUD: str = "openai/gpt-oss-120b"      # Best available on current Groq key
    SYNTHESIS_LLM_LOCAL: str = "qwen2.5:7b-instruct"

settings = Settings()