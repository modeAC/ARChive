"""CPU inference for the pinned INT8 Hugging Face retrieval encoders."""

from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer

from archive_app.model_cache import cache_directory, compact_tokenizer, external_weights


def _artifact(repo, revision, filename):
    try:
        return hf_hub_download(repo, filename, revision=revision, local_files_only=True)
    except LocalEntryNotFoundError:
        return hf_hub_download(repo, filename, revision=revision)


class SharedTokenizer:
    """Reference implementation for uncached or unsupported tokenizer revisions."""

    def __init__(self, filename, max_length):
        self.raw = Tokenizer.from_file(filename)
        self.raw.no_truncation()
        self.raw.no_padding()
        self.max_length = max_length
        self.pad_id = self.raw.token_to_id("<pad>")
        self._lock = Lock()

    def encode(self, text, *, add_special_tokens=True):
        with self._lock:
            return self.raw.encode(text, add_special_tokens=add_special_tokens).ids

    def count_tokens(self, text):
        return len(self.encode(text, add_special_tokens=False))

    def inference_batch(self, texts):
        # Counting a long section must never inherit the inference length limit.
        with self._lock:
            try:
                self.raw.enable_truncation(self.max_length)
                self.raw.enable_padding(pad_id=self.pad_id, pad_token="<pad>")
                return self.raw.encode_batch(texts)
            finally:
                self.raw.no_truncation()
                self.raw.no_padding()


class OnnxEncoder:
    def __init__(self, profile):
        self.profile = profile
        self.tokenizer_file = _artifact(profile.model, profile.revision, "tokenizer.json")
        directory = cache_directory(profile)
        self.tokenizer = compact_tokenizer(Path(self.tokenizer_file), profile, directory)
        if self.tokenizer is None:
            self.tokenizer = SharedTokenizer(self.tokenizer_file, profile.max_seq_length)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
        source = Path(_artifact(profile.model, profile.revision, profile.onnx_file))
        weights = external_weights(source, profile, directory)
        self.session = ort.InferenceSession(
            str(weights), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.output = next(item.name for item in self.session.get_outputs() if len(item.shape) == 3)
        self.dimensions = profile.dimensions

    def chunk_tokenizer(self):
        return self.tokenizer

    def encode(self, texts, *, prompt_name=None, batch_size=1):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        prefix = (
            self.profile.query_prefix if prompt_name == "query" else self.profile.passage_prefix
        )
        vectors = np.empty((len(texts), self.dimensions), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer.inference_batch(
                [prefix + s for s in texts[start : start + batch_size]]
            )
            ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
            mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                inputs["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run([self.output], inputs)[0]
            pooled = (hidden * mask.astype(np.float32)[:, :, None]).sum(axis=1) / mask.sum(
                axis=1, keepdims=True
            )
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.all(np.isfinite(norms) & (norms > 0)):
                raise ValueError("Embedding model returned an invalid vector.")
            vectors[start : start + len(tokens)] = pooled / norms
        return vectors[0] if single else vectors
