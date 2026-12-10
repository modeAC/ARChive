"""CPU inference for the pinned INT8 Hugging Face retrieval encoders."""

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer


def _artifact(repo, revision, filename):
    try:
        return hf_hub_download(repo, filename, revision=revision, local_files_only=True)
    except LocalEntryNotFoundError:
        return hf_hub_download(repo, filename, revision=revision)


class OnnxEncoder:
    def __init__(self, profile):
        self.e5 = profile.model.startswith("intfloat/multilingual-e5-")
        self.tokenizer_file = _artifact(profile.model, profile.revision, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(self.tokenizer_file)
        self.tokenizer.enable_truncation(512)
        pad = "<pad>" if self.e5 else "[PAD]"
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad), pad_token=pad)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
        weights = _artifact(profile.export_repo or profile.model,
                            profile.export_revision or profile.revision, profile.onnx_file)
        self.session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.output = next(item.name for item in self.session.get_outputs() if len(item.shape) == 3)
        self.dimensions = profile.dimensions

    def chunk_tokenizer(self):
        from transformers import PreTrainedTokenizerFast

        special = (dict(bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>")
                   if self.e5 else dict(cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]",
                                        pad_token="[PAD]"))
        return PreTrainedTokenizerFast(tokenizer_file=self.tokenizer_file, model_max_length=512, **special)

    def encode(self, texts, *, prompt_name=None, batch_size=1):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        if self.e5:
            prefix = "query: " if prompt_name == "query" else "passage: "
        else:
            prefix = "Represent this sentence for searching relevant passages: " if prompt_name == "query" else ""
        vectors = np.empty((len(texts), self.dimensions), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer.encode_batch([prefix + s for s in texts[start:start + batch_size]])
            ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
            mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                inputs["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run([self.output], inputs)[0]
            if self.e5:
                pooled = (hidden * mask.astype(np.float32)[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            else:
                pooled = hidden[:, 0]
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.all(np.isfinite(norms) & (norms > 0)):
                raise ValueError("Embedding model returned an invalid vector.")
            vectors[start:start + len(tokens)] = pooled / norms
        return vectors[0] if single else vectors
