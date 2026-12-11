import hashlib
import json
import os
import re
from contextlib import nullcontext
from copy import deepcopy
from functools import cached_property
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from archive_app.memory_guard import check_memory
from config import config


def _limit_mps_allocations(headroom):
    import torch

    mps = torch.mps
    ceiling = mps.driver_allocated_memory() + headroom
    fraction = min(1.0, ceiling / mps.recommended_max_memory())
    configured = float(os.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0"))
    if configured > 0:
        fraction = min(fraction, configured)
    mps.set_per_process_memory_fraction(fraction)


def _iter_document_chunks(
    path, converter, tokenizer, *, max_tokens=config.chunk_tokens, merge_peers=config.merge_peers
):
    from docling.chunking import HybridChunker
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")

    path = os.fspath(path)
    check_memory()
    conversion = converter.convert(path)
    check_memory()
    status = getattr(conversion, "status", ConversionStatus.SUCCESS)
    if status != ConversionStatus.SUCCESS:
        raise ValueError(f"Document conversion was incomplete ({status}).")
    document = conversion.document
    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=max_tokens),
        merge_peers=merge_peers,
    )

    for index, chunk in enumerate(chunker.chunk(dl_doc=document)):
        metadata = {
            "source": path,
            "headings": chunk.meta.headings or [],
            "items": [
                {"ref": item.self_ref, "locations": [p.model_dump(mode="json") for p in item.prov]}
                for item in chunk.meta.doc_items
            ],
        }
        yield {
            "path": path,
            "chunk_id": f"c{index}",
            "text": chunk.text,
            "embedding_text": chunker.contextualize(chunk),
            "metadata": metadata,
        }


def chunk_document(*args, **kwargs):
    return list(_iter_document_chunks(*args, **kwargs))


class Embedder:
    def __init__(self, settings=config, model_lock=None, memory_check=None):
        self.settings = settings
        self.model_lock = model_lock if model_lock is not None else nullcontext()
        self.memory_check = memory_check

    def _memory_headroom(self):
        return self.memory_check() if self.memory_check is not None else check_memory()

    @cached_property
    def device_type(self):
        if self.settings.onnx_profile or self.settings.embedding_device == "cpu":
            return "cpu"
        import torch

        device = torch.accelerator.current_accelerator(check_available=True)
        return device.type if device is not None else "cpu"

    @property
    def precision(self):
        if self.settings.onnx_profile:
            return "int8"
        if self.settings.embedding_precision != "auto":
            return self.settings.embedding_precision
        return "float16" if self.device_type in ("cuda", "mps") else "model"

    @property
    def batch_size(self):
        if self.settings.embedding_batch_size is not None:
            return self.settings.embedding_batch_size
        if self.settings.onnx_profile:
            return 1
        return 8 if self.device_type == "mps" else 32

    @cached_property
    def cache_key(self):
        """Identity of this processor's extraction and document-vector inputs."""
        from huggingface_hub.constants import HF_HUB_CACHE

        revision = self.settings.resolved_embedding_revision or ""
        if (
            not re.fullmatch(r"[0-9a-fA-F]{40}", revision)
            or Path(self.settings.embedding_model).is_dir()
        ):
            return None
        artifacts = os.getenv("DOCLING_ARTIFACTS_PATH")
        if artifacts and not self.settings.conversion_revision:
            return None
        # Docling's default layout weights can change without a package upgrade.
        hub = Path(HF_HUB_CACHE)
        conversion_refs = {
            str(ref.relative_to(hub)): ref.read_text().strip()
            for ref in hub.glob("models--docling-project--*/refs/**/*")
            if ref.is_file()
        }
        packages = {}
        for name in (
            "docling",
            "docling-core",
            "docling-parse",
            "pypdfium2",
            "docling-ibm-models",
            "ocrmac",
            "rapidocr",
            "onnxruntime",
            "easyocr",
            "sentence-transformers",
            "transformers",
            "tokenizers",
            "torch",
        ):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                pass
        identity = [
            type(self).__module__,
            type(self).__qualname__,
            1,
            packages,
            conversion_refs,
            artifacts,
            self.settings.conversion_revision,
            self.settings.embedding_model,
            revision,
            self.settings.embedding_dimensions,
            self.settings.chunk_tokens,
            self.settings.merge_peers,
            self.settings.pdf_mode,
            self.precision,
            self.device_type,
            # The pinned model revision fixes dtype when the policy is "model".
        ]
        if self.settings.onnx_profile:
            identity.extend([self.settings.onnx_profile.index_identity, self.batch_size])
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    @cached_property
    def model(self):
        self._memory_headroom()
        if self.settings.onnx_profile:
            from archive_app.onnx_encoder import OnnxEncoder

            return OnnxEncoder(self.settings.onnx_profile)
        import torch
        from sentence_transformers import SentenceTransformer

        headroom = self._memory_headroom()
        if self.device_type == "mps":
            _limit_mps_allocations(headroom)
        options = {} if self.precision == "model" else {"model_kwargs": {"dtype": self.precision}}
        return SentenceTransformer(
            self.settings.embedding_model,
            revision=self.settings.resolved_embedding_revision,
            device=self.device_type,
            **options,
        )

    @cached_property
    def chunk_tokenizer(self):
        # Encoding changes the tokenizer's padding/truncation state during a query.
        if self.settings.onnx_profile:
            return self.model.chunk_tokenizer()
        return deepcopy(self.model.tokenizer)

    @cached_property
    def converter(self):
        from docling.document_converter import DocumentConverter

        return DocumentConverter()

    @cached_property
    def pdf_converter(self):
        from archive_app.pdf_conversion import AutomaticPdfConverter

        return AutomaticPdfConverter(self.converter)

    def _encode(self, texts, **kwargs):
        model = self.model
        headroom = self._memory_headroom()
        if getattr(getattr(model, "device", None), "type", None) == "mps":
            _limit_mps_allocations(headroom)
        return model.encode(texts, **kwargs)

    def process_query(self, queries):
        return self._encode(queries, prompt_name="query")

    def chunks(self, path, *, max_tokens=None, merge_peers=None):
        return self._chunk(path, chunk_document, max_tokens, merge_peers)

    def iter_chunks(self, path):
        return self._chunk(path, _iter_document_chunks, None, None)

    def _chunk(self, path, chunk, max_tokens, merge_peers):
        with self.model_lock:
            tokenizer = self.chunk_tokenizer
        max_tokens = self.settings.chunk_tokens if max_tokens is None else max_tokens
        profile = self.settings.onnx_profile
        if profile:
            # Docling counts the contextualized text. The encoder also adds a prefix and special tokens.
            overhead = len(tokenizer.encode(profile.passage_prefix))
            max_tokens = min(max_tokens, profile.max_seq_length - overhead)
        auto_pdf = self.settings.pdf_mode == "auto" and Path(path).suffix.lower() == ".pdf"
        return chunk(
            path,
            self.pdf_converter if auto_pdf else self.converter,
            tokenizer,
            max_tokens=max_tokens,
            merge_peers=self.settings.merge_peers if merge_peers is None else merge_peers,
        )

    def process_document(
        self, path: str, *, max_tokens=None, merge_peers=None, cached_vectors=None
    ):
        rows = self.chunks(path, max_tokens=max_tokens, merge_peers=merge_peers)
        self._embed_rows(rows, dict(cached_vectors or {}))
        return rows

    def process_documents(self, paths, *, cached_vectors=None):
        """Chunk related snapshots in order and encode each distinct input once."""
        vectors = dict(cached_vectors or {})
        documents = []
        for path in paths:
            rows = self.chunks(path)
            self._embed_rows(rows, vectors)
            documents.append(rows)
        return documents

    def _embed_rows(self, rows, vectors):
        # Group similar lengths to limit padding, retaining passage order in rows.
        missing = dict.fromkeys(
            r["embedding_text"] for r in rows if r["embedding_text"] not in vectors
        )
        pending = sorted(missing, key=len, reverse=True)
        batch_size = self.batch_size
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            with self.model_lock:
                encoded = self._encode(batch, batch_size=batch_size)
            vectors.update(zip(batch, encoded, strict=True))
        for row in rows:
            row["vector"] = vectors[row["embedding_text"]]
