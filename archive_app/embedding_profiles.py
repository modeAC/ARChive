"""Pinned launch profiles. Worker memory budgets are expressed in MiB."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingProfile:
    model: str
    revision: str
    dimensions: int
    memory_mib: int
    onnx_file: str = ""
    max_seq_length: int = 512
    passage_prefix: str = ""
    query_prefix: str = ""

    @property
    def index_identity(self):
        # Two reserved fields preserve the identity of existing Qwen and E5 archives.
        return "|".join((self.model, self.revision, "", "",
                         self.onnx_file or "sentence-transformers"))


PROFILES = {
    "qwen": EmbeddingProfile("Qwen/Qwen3-Embedding-0.6B",
                             "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", 1024, 3072,
                             max_seq_length=32768),
    "minilm-l12": EmbeddingProfile("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                                   "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", 384, 1216,
                                   "onnx/model_qint8_arm64.onnx", max_seq_length=128),
    "e5-small": EmbeddingProfile("intfloat/multilingual-e5-small",
                                 "614241f622f53c4eeff9890bdc4f31cfecc418b3", 384, 1152,
                                 "onnx/model_qint8_avx512_vnni.onnx",
                                 passage_prefix="passage: ", query_prefix="query: "),
    "e5-large": EmbeddingProfile("intfloat/multilingual-e5-large",
                                 "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", 1024, 2048,
                                 "onnx/model_qint8_avx512_vnni.onnx",
                                 passage_prefix="passage: ", query_prefix="query: "),
}
