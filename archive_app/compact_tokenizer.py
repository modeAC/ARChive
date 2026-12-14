"""CPU tokenizer for the three pinned multilingual Unigram profiles.

The disposable builder packs token prefixes into breadth-first trie nodes. A
node stores its first child, child count, incoming byte and terminal token ID.
At inference time the worker maps these nodes and scores directly from disk.
"""
import json
import mmap
import re
import sys
from array import array
from bisect import bisect_left
from collections import deque
from functools import lru_cache, partial
from hashlib import sha256
from itertools import chain, islice
from pathlib import Path
from struct import Struct
from typing import NamedTuple

from tokenizers import Tokenizer

from archive_app.embedding_profiles import PROFILES

# SHA-256 of the publisher's JSON and of the compact binary derived from it.
# The larger E5 model and MiniLM have identical preprocessing and vocabulary.
_SIGNATURES = {
    "e5-small": (
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        "cba9c160790362a52687365a6e0e047a28d1d8887e8c7a55a729d7961e51048c",
    ),
    "e5-large": (
        "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
        "b8f1b82eabf3c9573e1ac883acf007eb1b18dcbafd7c62d628977f950e561014",
    ),
    "minilm-l12": (
        "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
        "b8f1b82eabf3c9573e1ac883acf007eb1b18dcbafd7c62d628977f950e561014",
    ),
}
_HEADER = Struct("<8sIIdI4x")
_NODE = Struct("<IHBBI")
_NO_TOKEN = 0xFFFFFFFF
_SPECIAL = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 250001}
_SPECIAL_PATTERN = re.compile("|".join(map(re.escape, _SPECIAL)))


def _profile_name(profile):
    for name in _SIGNATURES:
        if profile == PROFILES[name]:
            return name
    raise ValueError("Compact tokenization requires a supported pinned profile.")


def build_tokenizer(source_json, destination, profile):
    """Build in the caller's staging directory, outside the inference worker."""
    name = _profile_name(profile)
    with Path(source_json).open("rb") as source:
        # Bound a failed/misdirected cache lookup before loading a JSON document.
        if source.seek(0, 2) > 18 * 1024**2:
            raise ValueError("Unexpected tokenizer file size.")
        source.seek(0)
        data = source.read()
    if sha256(data).hexdigest() != _SIGNATURES[name][0]:
        raise ValueError("Tokenizer file does not match the pinned revision.")
    config = json.loads(data)
    del data
    vocab = config["model"]["vocab"]
    config.update(
        model={"type": "WordLevel", "vocab": {"<unk>": 0}, "unk_token": "<unk>"},
        added_tokens=[],
        post_processor=None,
        decoder=None,
        truncation=None,
        padding=None,
    )
    # Keep the original Rust normalization/pre-tokenization pipeline in a small tokenizer.
    pipeline = json.dumps(config).encode()
    words = sorted((text.encode(), token_id) for token_id, (text, _) in enumerate(vocab))
    scores = array("d", (score for _, score in vocab))
    unknown_score = min(scores) - 10.0
    if sys.byteorder != "little":
        scores.byteswap()
    del vocab

    # Each queued range contains the sorted vocabulary entries sharing one prefix.
    queue = deque([(0, len(words), 0, 0)])
    node_count = 1
    nodes = bytearray()
    while queue:
        start, end, depth, label = queue.popleft()
        token_id = _NO_TOKEN
        if len(words[start][0]) == depth:
            token_id = words[start][1]
            start += 1
        first_child = node_count
        while start < end:
            byte = words[start][0][depth]
            stop = start + 1
            while stop < end and words[stop][0][depth] == byte:
                stop += 1
            queue.append((start, stop, depth + 1, byte))
            node_count += 1
            start = stop
        nodes.extend(_NODE.pack(first_child, node_count - first_child, label, 0, token_id))

    with Path(destination).open("wb") as out:
        out.write(_HEADER.pack(b"ARCTOK1\0", len(pipeline), len(scores), unknown_score, node_count))
        out.write(pipeline)
        out.write(bytes(-len(pipeline) % 8))
        scores.tofile(out)
        out.write(nodes)


def _segment(nodes, labels, scores, unknown_score, piece):
    """Find the highest-scoring Unigram path with the publisher's float64 tie rule."""
    text = piece.encode()
    length = len(text)
    # The pinned vocabularies' longest token is 48 UTF-8 bytes. One byte
    # per backtracking step suffices even for a very long unbroken section.
    step = bytearray(length + 1)
    tokens = array("I", [0]) * (length + 1)
    # Scores expire once their start has been processed. No pinned token spans
    # 64 bytes, so only the backlinks need to grow with the input.
    best = [float("-inf")] * 64
    best[0] = 0
    start = 0
    while start < length:
        origin = best[start % 64]
        best[start % 64] = float("-inf")
        byte = text[start]
        width = 1 if byte < 128 else 2 if byte < 224 else 3 if byte < 240 else 4
        node = 0
        has_single_char = False
        for pos in range(start, length):
            first = nodes[node * 3]
            limit = first + (nodes[node * 3 + 1] & 0xFFFF)
            node = bisect_left(labels, text[pos], first, limit)
            if node == limit or labels[node] != text[pos]:
                break
            token = nodes[node * 3 + 2]
            if token != _NO_TOKEN:
                end = pos + 1
                has_single_char |= end == start + width
                score = origin + scores[token]
                if score > best[end % 64]:
                    best[end % 64], step[end], tokens[end] = score, end - start, token
        end = start + width
        if not has_single_char and origin + unknown_score > best[end % 64]:
            best[end % 64], step[end], tokens[end] = origin + unknown_score, width, 3
        start = end

    result = []
    end = length
    while end:
        token = tokens[end]
        if token != 3 or not result or result[-1] != 3:
            result.append(token)
        end -= step[end]
    result.reverse()
    return result


class _Encoding(NamedTuple):
    ids: list
    attention_mask: list


class _CompactTokenizer:
    def __init__(self, mapped, profile, name):
        _, pipeline_length, vocab_size, unknown_score, _ = _HEADER.unpack_from(mapped)
        start = _HEADER.size
        end = start + pipeline_length
        pipeline = Tokenizer.from_str(mapped[start:end].decode())
        self.normalizer = pipeline.normalizer
        self.pre_tokenizer = pipeline.pre_tokenizer
        self.strip_before_mask = name != "e5-small"
        self.max_tokens = profile.max_seq_length
        view = memoryview(mapped)
        start = end + (-pipeline_length % 8)
        end = start + vocab_size * 8
        scores = view[start:end].cast("d")
        nodes = view[end:]
        self.segment = partial(
            _segment, nodes.cast("I"), nodes[6 :: _NODE.size], scores, unknown_score
        )
        self.cached_segment = lru_cache(maxsize=2048)(self.segment)

    def _ordinary_pieces(self, text):
        clean = self.normalizer.normalize_str(text)
        for piece, _ in self.pre_tokenizer.pre_tokenize_str(clean):
            # Never hold entire source sections in the word cache.
            yield (self.cached_segment if len(piece) <= 64 else self.segment)(piece)

    def _pieces(self, text):
        start = 0
        for match in _SPECIAL_PATTERN.finditer(text):
            preceding = text[start : match.start()]
            special = match.group()
            if self.strip_before_mask and special == "<mask>":
                preceding = preceding.rstrip()
            yield from self._ordinary_pieces(preceding)
            yield (_SPECIAL[special],)
            start = match.end()
        yield from self._ordinary_pieces(text[start:])

    def encode(self, text, *, add_special_tokens=True):
        ids = chain.from_iterable(self._pieces(text))
        return [0, *ids, 2] if add_special_tokens else list(ids)

    def count_tokens(self, text):
        return sum(map(len, self._pieces(text)))

    def inference_batch(self, texts):
        batch = [
            [0, *islice(chain.from_iterable(self._pieces(text)), self.max_tokens - 2), 2]
            for text in texts
        ]
        width = max(map(len, batch), default=0)
        return [
            _Encoding(ids + [1] * (width - len(ids)), [1] * len(ids) + [0] * (width - len(ids)))
            for ids in batch
        ]


def load_tokenizer(filename, profile):
    """Map a verified derived artifact. The source tokenizer JSON is never read here."""
    name = _profile_name(profile)
    if sys.byteorder != "little":
        raise ValueError("The compact tokenizer requires a little-endian host.")
    with Path(filename).open("rb") as stream:
        mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    # Checking the entire deterministic artifact also verifies every offset and token ID.
    if sha256(mapped).hexdigest() != _SIGNATURES[name][1]:
        mapped.close()
        raise ValueError("Invalid compact tokenizer for the selected profile.")
    return _CompactTokenizer(mapped, profile, name)
