"""Let Docling split complete sections using the encoder's untruncated counts."""

from collections.abc import Callable

from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer


class CountingTokenizer(BaseTokenizer):
    count: Callable[[str], int]
    max_tokens: int

    def count_tokens(self, text):
        return self.count(text)

    def get_max_tokens(self):
        return self.max_tokens

    def get_tokenizer(self):
        # semchunk accepts a counter. Passing a tokenizer can copy its whole vocabulary.
        return self.count


def docling_tokenizer(tokenizer, max_tokens):
    if hasattr(tokenizer, "count_tokens"):
        return CountingTokenizer(count=tokenizer.count_tokens, max_tokens=max_tokens)

    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    return HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=max_tokens)
