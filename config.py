import os
from dataclasses import dataclass
from pathlib import Path

FROZEN_INDEX_ENCODER = "Qwen/Qwen3-Embedding-0.6B"


@dataclass(frozen=True)
class RuntimeConfig:
    """Shared defaults for indexing, retrieval, and local inference.

    At startup, ARCHIVE_DB, ARCHIVE_PORT, and MLX_BASE_URL override the
    database path, web port, and chat endpoint. Changing the embedding model
    or vector dimensions requires rebuilding the index.

    result_limit counts files in document mode. In merged chat, vector_candidates
    limits the input to reranking and evidence_chunks caps the evidence after
    keyword fallback. Set keyword_queries to zero to disable fallback.
    """

    database_path: str = str(Path(__file__).resolve().parent / "ex_lancedb")
    web_port: int = 8765
    chat_base_url: str = "http://127.0.0.1:8080/v1"
    served_model: str = "default_model"
    mlx_model: str = "mlx-community/Qwen3-1.7B-4bit"

    embedding_model: str = FROZEN_INDEX_ENCODER
    benchmark_embedding_model: str = FROZEN_INDEX_ENCODER
    benchmark_embedding_revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    embedding_dimensions: int = 1024
    chunk_tokens: int = 256
    merge_peers: bool = True

    temperature: float = 0
    chat_max_tokens: int = 256
    direct_max_tokens: int = 160

    enable_thinking: bool = False
    benchmark_seed: int = 42
    benchmark_timeout: int = 180

    result_limit: int = 5
    web_result_cap: int = 50
    chat_passage_mode: str = "merged"
    filename_weight: float = 0.2
    filename_pool_multiplier: int = 2
    vector_candidates: int = 10
    evidence_chunks: int = 5
    ranked_per_document: int = 5
    neighbor_radius: int = 2
    keyword_queries: int = 2

    language_sample_chunks: int = 10
    language_chars_per_chunk: int = 500
    language_min_letters: int = 40
    language_min_probability: float = 0.8


config = RuntimeConfig(
    database_path=os.getenv("ARCHIVE_DB", RuntimeConfig.database_path),
    web_port=int(os.getenv("ARCHIVE_PORT", RuntimeConfig.web_port)),
    chat_base_url=os.getenv("MLX_BASE_URL", RuntimeConfig.chat_base_url),
)
