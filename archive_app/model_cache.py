"""Build private, replaceable inference artifacts without editing the Hub cache."""

import hashlib
import logging
import mmap
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from archive_app.embedding_profiles import PROFILES

_ALIGNMENT = 16384


def _read_varint(data, start):
    value = 0
    for shift in range(0, 70, 7):
        byte = data[start]
        value |= (byte & 127) << shift
        start += 1
        if byte < 128:
            return value, start
    raise ValueError("Invalid protobuf integer")


def _bytes_field(number, value):
    # All length-delimited fields we write have one-byte tags.
    output = bytearray([(number << 3) | 2])
    size = len(value)
    while size >= 128:
        output.append((size & 127) | 128)
        size >>= 7
    output.append(size)
    output.extend(value)
    return output


def _rewrite(data, number, transform):
    """Rewrite one repeated protobuf bytes field, copying all other fields verbatim.

    Only applied to checksum-pinned ONNX files. A full ModelProto parse would
    materialize hundreds of MiB of tensor data during the very first launch.
    """
    result = bytearray()
    pos = 0
    while pos < len(data):
        start = pos
        tag, pos = _read_varint(data, pos)
        wire = tag & 7
        if wire == 2:
            length, offset = _read_varint(data, pos)
            pos = offset + length
            if tag >> 3 == number:
                # Release slices even if a write fails midway through a large tensor.
                with data[offset:pos] as value:
                    result.extend(transform(value))
                continue
        elif wire == 0:
            _, pos = _read_varint(data, pos)
        elif wire in (1, 5):
            pos += 8 if wire == 1 else 4
        else:
            raise ValueError("Unsupported protobuf wire type")
        result.extend(data[start:pos])
    return result


def _pack(source, graph, weights):
    # ONNX ModelProto.graph (7) -> GraphProto.initializer (5) ->
    # TensorProto.raw_data (9). Large tensors become external_data (13)
    # references with data_location (14) set to EXTERNAL (1).
    def external(raw):
        # Keep one-page biases inline. E5-large marks them with an explicit
        # data_location=DEFAULT after raw_data, which would override EXTERNAL.
        # All larger tensors in the checksum-pinned graphs omit data_location.
        if len(raw) <= _ALIGNMENT:
            return _bytes_field(9, raw)
        target.seek(-target.tell() % _ALIGNMENT, os.SEEK_CUR)
        offset = target.tell()
        target.write(raw)
        result = bytearray()
        for key, value in (("location", weights.name), ("offset", offset), ("length", len(raw))):
            entry = _bytes_field(1, key.encode()) + _bytes_field(2, str(value).encode())
            result.extend(_bytes_field(13, entry))
        result.extend(b"\x70\x01")
        return result

    def initializer(tensor):
        return _bytes_field(5, _rewrite(tensor, 9, external))

    with source.open("rb") as stream, weights.open("wb") as target:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            with memoryview(data) as view:
                model = _rewrite(view, 7, lambda g: _bytes_field(7, _rewrite(g, 5, initializer)))
            graph.write_bytes(model)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Published ONNX, rewritten graph, aligned data. Never parse an unknown graph,
# or trust a partial cache publication when opening the inference session.
_WEIGHTS = {
    "e5-small": (
        "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
        "799f396223f2777e2c829a8ce4df418ef763e59fe75df8214614d4615b4c3596",
        "a6caef2c2297b9b089ea7c1189b3faed0dbac9f9a408c58d85ed3ebc36804e8f",
    ),
    "e5-large": (
        "46f5d13dba7ade0160c67d346087d870162950882be17ff9319f873cf6fedff1",
        "892e3d68638fb8911aa190ba25dcc4075fee5a612bca881b93e05183cf446331",
        "1fbe9fd56e358cec2d6f56bfb0764050ab25a316850f497a0745b8e6aa7cef5e",
    ),
    "minilm-l12": (
        "783fea82d71a58179b830a4dbd2d58447e640609e98eedf9ffa12622d375a672",
        "07ddca4a02a0868ba273a847d61edda35c40080ef0ac3bc631155970283c088d",
        "487603a679125628d794ef22661e5dec573d05c8b506d706d127f17b1da14a8e",
    ),
}


def cache_directory(profile):
    from huggingface_hub.constants import HF_HOME

    root = os.getenv("ARCHIVE_MODEL_CACHE") or Path(HF_HOME) / "archive"
    return Path(root).expanduser().resolve() / profile.revision


def external_weights(source, profile, directory):
    """Return an equivalent file-backed graph, or use the ordinary published model."""
    name = next((key for key, value in PROFILES.items() if value == profile), None)
    if name not in _WEIGHTS:
        return source
    original, graph_hash, data_hash = _WEIGHTS[name]
    graph = directory / "model.onnx"
    weights = directory / "weights.bin"
    try:
        if (
            graph.is_file()
            and weights.is_file()
            and _digest(graph) == graph_hash
            and _digest(weights) == data_hash
        ):
            return graph
        if _digest(source) != original:
            return source
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as scratch:
            new_graph = Path(scratch) / graph.name
            new_weights = Path(scratch) / weights.name
            _pack(source, new_graph, new_weights)
            if _digest(new_graph) != graph_hash or _digest(new_weights) != data_hash:
                raise ValueError("Unexpected ONNX artifact digest")
            # For one pinned revision all writers produce identical bytes. The graph
            # is visible last, and existing mappings keep the original inode.
            new_weights.replace(weights)
            new_graph.replace(graph)
        return graph
    except (OSError, ValueError) as exc:
        logging.warning("Using original ONNX file because packing failed (%s)", exc)
        return source


def compact_tokenizer(source, profile, directory):
    from archive_app.compact_tokenizer import load_tokenizer

    name = next((key for key, value in PROFILES.items() if value == profile), None)
    if name is None:
        return None
    destination = directory / "tokenizer.bin"
    try:
        try:
            return load_tokenizer(destination, profile)
        except (FileNotFoundError, ValueError):
            pass
        # Drop the full decoded vocabulary and all builder allocations on exit.
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as scratch:
            packed = Path(scratch) / destination.name
            subprocess.run(
                [sys.executable, "-m", "archive_app.model_cache", name, source.resolve(), packed],
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                timeout=120,
            )
            tokenizer = load_tokenizer(packed, profile)
            packed.replace(destination)
            return tokenizer
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logging.warning("Using the shared standard tokenizer because packing failed (%s)", exc)
        return None


if __name__ == "__main__":
    from archive_app.compact_tokenizer import build_tokenizer

    name, source, destination = sys.argv[1:]
    build_tokenizer(Path(source), Path(destination), PROFILES[name])
