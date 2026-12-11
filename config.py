import os
from dataclasses import dataclass
from pathlib import Path

from archive_app.embedding_profiles import DEFAULT_PROFILE_NAME, PROFILES, EmbeddingProfile

profile_name = os.getenv("ARCHIVE_EMBEDDING_MODEL", DEFAULT_PROFILE_NAME)
if profile_name not in PROFILES:
    raise ValueError(f"Unknown ARCHIVE_EMBEDDING_MODEL {profile_name!r}. Choose from {', '.join(PROFILES)}.")
profile = PROFILES[profile_name]
default_archive = Path(__file__).resolve().parent / "ex_lancedb"
archive_base = Path(os.getenv("ARCHIVE_DB", default_archive)).expanduser().resolve()
archive_path = archive_base.with_name(f"{archive_base.name}.{profile_name}")


@dataclass(frozen=True)
class RuntimeConfig:
    """Shared defaults for indexing, retrieval, and local inference.

    At startup, ARCHIVE_DB, ARCHIVE_PORT, and MLX_BASE_URL override the
    archive base path, web port, and chat endpoint. Each embedding model
    opens a separate archive next to the base path.

    result_limit counts files in document mode. In merged chat, vector_candidates
    limits the input to reranking and evidence_chunks caps the evidence after
    keyword fallback. Set keyword_queries to zero to disable fallback.
    """

    database_path: str = str(archive_path)
    web_port: int = 8765
    chat_base_url: str = "http://127.0.0.1:8080/v1"
    served_model: str = "default_model"
    mlx_model: str = "mlx-community/Qwen3-1.7B-4bit"

    embedding_profile: EmbeddingProfile = profile
    embedding_device: str = "auto"
    embedding_precision: str = "auto"
    embedding_batch_size: int | None = None
    pdf_mode: str = "auto"
    memory_limit_mib: int | None = None
    conversion_revision: str | None = None
    # Historical benchmark metadata for the frozen public-index.parquet fixture.
    benchmark_embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    benchmark_embedding_revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    embedding_memory_mib: int = profile.memory_mib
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

    def __post_init__(self):
        if type(self.embedding_memory_mib) is not int or self.embedding_memory_mib < 1:
            raise ValueError("embedding_memory_mib must be a positive integer")
        if self.embedding_device not in {"auto", "cpu"}:
            raise ValueError("embedding_device must be auto or cpu")
        if self.embedding_precision not in {"auto", "model", "int8"}:
            raise ValueError("Embedding profiles require their published INT8 weights")
        if self.embedding_batch_size is not None and (
            type(self.embedding_batch_size) is not int or self.embedding_batch_size < 1
        ):
            raise ValueError("embedding_batch_size must be a positive integer")
        if self.pdf_mode not in {"auto", "standard"}:
            raise ValueError("pdf_mode must be auto or standard")

    @property
    def embedding_model(self):
        return self.embedding_profile.model

    @property
    def embedding_dimensions(self):
        return self.embedding_profile.dimensions


config = RuntimeConfig(
    embedding_memory_mib=int(os.getenv("ARCHIVE_EMBEDDING_MEMORY_MIB", profile.memory_mib)),
    embedding_device=os.getenv("ARCHIVE_EMBEDDING_DEVICE", RuntimeConfig.embedding_device),
    embedding_precision=os.getenv("ARCHIVE_EMBEDDING_PRECISION", RuntimeConfig.embedding_precision),
    embedding_batch_size=int(os.environ["ARCHIVE_EMBEDDING_BATCH_SIZE"])
    if "ARCHIVE_EMBEDDING_BATCH_SIZE" in os.environ
    else None,
    pdf_mode=os.getenv("ARCHIVE_PDF_MODE", RuntimeConfig.pdf_mode),
    memory_limit_mib=int(os.environ["ARCHIVE_MEMORY_LIMIT_MIB"])
    if "ARCHIVE_MEMORY_LIMIT_MIB" in os.environ
    else None,
    web_port=int(os.getenv("ARCHIVE_PORT", RuntimeConfig.web_port)),
    chat_base_url=os.getenv("MLX_BASE_URL", RuntimeConfig.chat_base_url),
)
