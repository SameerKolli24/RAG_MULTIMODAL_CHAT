# ragkit/config.py
import os
from typing import Tuple, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

# Optional: load .env into process env so downstream libs can read it too
try:
    from dotenv import load_dotenv  # pip install python-dotenv
    load_dotenv(override=False)
except Exception:
    pass


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    # Paths
    data_dir: str = "data"
    img_dir: str = "data/_extracted_images"
    cache_dir: str = "data/_image_summaries_cache"
    index_dir: str = "indexes/faiss_main"

    # Models
    model_qa: str = "gpt-4o"
    model_vision: str = "gpt-4o-mini"
    model_embed: str = "text-embedding-3-large"

    # Retrieval
    id_key: str = "doc_id"
    top_k_dense: int = 12
    top_k_bm25: int = 12
    rrf_k: int = 60
    max_parents: int = 12

    # Ingestion / splitting
    chunk_size: int = 1000
    chunk_overlap: int = 200
    min_pixels: int = 32 * 32
    unstructured_langs: Tuple[str, ...] = ("eng",)

    # Vision concurrency & rate limit
    vision_qps: float = 2.0
    vision_workers: int = 5

    # Reliability / timeouts / retries
    llm_timeout_sec: int = 90
    llm_max_retries: int = 6
    embed_timeout_sec: int = 90
    embed_max_retries: int = 6

    # Batching & memory guardrails
    embed_batch_size: int = 128
    max_images_to_summarize: Optional[int] = None

    # Observability
    metrics_port: Optional[int] = None  # e.g., 8000 to expose /metrics

    # Ops
    log_json: bool = True
    enable_ocr: bool = True


settings = Settings()

# Normalize OPENAI_API_KEY for LangChain/OpenAI clients
if not os.environ.get("OPENAI_API_KEY"):
    alt = (
        os.environ.get("openai_api_key")
        or os.environ.get("OpenAI_API_Key")
        or os.environ.get("openaiApiKey")
    )
    if alt:
        os.environ["OPENAI_API_KEY"] = alt

# Ensure required directories exist
os.makedirs(settings.img_dir, exist_ok=True)
os.makedirs(settings.cache_dir, exist_ok=True)
os.makedirs(os.path.dirname(settings.index_dir), exist_ok=True)
