"""Pinned launch profiles. Worker memory budgets are expressed in MiB."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingProfile:
    model: str
    revision: str
    dimensions: int
    memory_mib: int
    onnx_file: str = ""
    export_repo: str = ""
    export_revision: str = ""

    @property
    def index_identity(self):
        return "|".join((self.model, self.revision, self.export_repo, self.export_revision,
                         self.onnx_file or "sentence-transformers"))


PROFILES = {
    "qwen": EmbeddingProfile("Qwen/Qwen3-Embedding-0.6B",
                             "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", 1024, 3072),
    "bge-small": EmbeddingProfile("BAAI/bge-small-en-v1.5",
                                  "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384, 768,
                                  "onnx/model_int8.onnx", "Xenova/bge-small-en-v1.5",
                                  "ea104dacec62c0de699686887e3f920caeb4f3e3"),
    "e5-small": EmbeddingProfile("intfloat/multilingual-e5-small",
                                 "614241f622f53c4eeff9890bdc4f31cfecc418b3", 384, 1152,
                                 "onnx/model_qint8_avx512_vnni.onnx"),
    "e5-large": EmbeddingProfile("intfloat/multilingual-e5-large",
                                 "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", 1024, 2048,
                                 "onnx/model_qint8_avx512_vnni.onnx"),
}
