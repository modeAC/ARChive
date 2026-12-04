import os
from functools import cached_property

from config import config


def chunk_document(
    path, converter, tokenizer, *, max_tokens=config.chunk_tokens, merge_peers=config.merge_peers
) -> list[dict]:
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")

    path = os.fspath(path)
    document = converter.convert(path).document
    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=max_tokens),
        merge_peers=merge_peers,
    )

    rows = []
    for index, chunk in enumerate(chunker.chunk(dl_doc=document)):
        metadata = {
            "source": path,
            "headings": chunk.meta.headings or [],
            "items": [
                {"ref": item.self_ref, "locations": [p.model_dump(mode="json") for p in item.prov]}
                for item in chunk.meta.doc_items
            ],
        }
        rows.append(
            {
                "path": path,
                "chunk_id": f"c{index}",
                "text": chunk.text,
                "embedding_text": chunker.contextualize(chunk),
                "metadata": metadata,
            }
        )
    return rows


class Embedder:
    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(config.embedding_model)

    @cached_property
    def converter(self):
        from docling.document_converter import DocumentConverter

        return DocumentConverter()

    def process_query(self, queries):
        return self.model.encode(queries, prompt_name="query")

    def process_document(
        self,
        path: str,
        *,
        max_tokens: int = config.chunk_tokens,
        merge_peers: bool = config.merge_peers,
    ) -> list[dict]:
        rows = chunk_document(
            path,
            self.converter,
            self.model.tokenizer,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
        )

        if rows:
            vectors = self.model.encode([row["embedding_text"] for row in rows])
            for row, vector in zip(rows, vectors, strict=True):
                row["vector"] = vector
        return rows
