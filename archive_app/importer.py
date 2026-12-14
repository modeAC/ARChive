"""Incremental imports. A processor supplies cache_key and process_document()."""

import hashlib
from contextlib import nullcontext
import json
from pathlib import Path

from archive_app.document_metadata import canonical_source_path, chunk_metadata
from archive_app.archive_db import _literal
from archive_app.history.store import Store
from archive_app.memory_guard import check_memory
from archive_app.index_staging import staging


def _source_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _receipt(metadata_json):
    receipt = chunk_metadata(metadata_json).get("_import")
    return receipt if isinstance(receipt, dict) else {}


def _previous_vectors(db, key, processor_key):
    data = db.document_chunks(key, ["embedding_text", "vector", "metadata_json"])
    return {
        text.as_py(): vector.values.to_numpy()
        for text, vector, metadata in zip(*data.columns, strict=True)
        if _receipt(metadata.as_py()).get("processor") == processor_key
    }


def _capture_if_tracked(store, path, key, db, processor_key):
    if store is None or not any(store.document(name) for name in dict.fromkeys((key, str(path)))):
        return None
    result = store.capture_source(path, processor_key, index_path=key)
    status = result["index_status"]
    return {
        "count": db.chunks.count_rows(f"path = {_literal(result['index_path'])}"),
        "unchanged": result["unchanged"] and status == "complete",
        "index_status": status,
    }


def import_file(path, db, processor, *, publish_lock=None, admission=None):
    stage_document = getattr(processor, "stage_document", None)
    with staging() if stage_document else nullcontext() as stage:
        return _import_file(path, db, processor, publish_lock, admission, stage)


def _import_file(path, db, processor, publish_lock, admission, stage):
    """Import one file and return its passage count and unchanged status.

    A processor's cache_key identifies its conversion and encoding settings.
    Its process_document method receives prior vectors keyed by exact embedding_text.
    A None key disables persistent reuse.
    """
    check_memory()
    path = canonical_source_path(path)
    initial = _source_version(path)
    key = db.indexed_path(str(path))
    processor_key = processor.cache_key
    if stage is not None and isinstance(processor_key, str) and processor_key.startswith("pending:"):
        processor_key = None
    uri = getattr(getattr(db, "db", None), "uri", None)
    store = Store(uri) if isinstance(uri, (str, Path)) else None
    if tracked := _capture_if_tracked(store, path, key, db, processor_key):
        return tracked
    receipt = None
    vectors = {}
    unchanged = False
    if processor_key is not None:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if stage is None:
            previous = db.catalog_chunks(key)
            count = len(previous)
            receipt = {"processor": processor_key, "sha256": digest, "count": count}
            receipts = [_receipt(row["metadata_json"]) for row in previous]
            unchanged = bool(previous) and all(old == receipt for old in receipts)
            if not unchanged and any(old.get("processor") == processor_key for old in receipts):
                vectors = _previous_vectors(db, key, processor_key)
        else:
            count, record = db.inspect_import(key, digest, processor_key, source_version=initial)
            unchanged = bool(count)
            receipt = {"processor": processor_key, "sha256": digest, "count": count}

    if not unchanged:
        with admission if admission is not None else nullcontext():
            if stage is None:
                rows = processor.process_document(str(path), cached_vectors=vectors)
            else:
                prior_key = processor_key if db.read_document(key) else None
                rows = processor.stage_document(str(path), stage, uri, key, prior_key)
        if not rows:
            raise ValueError("No readable passages found.")
        if receipt is not None:
            receipt["count"] = len(rows)
            if stage is None:
                for row in rows:
                    row.setdefault("metadata", {})["_import"] = receipt
    # A web retrieval can read the match and then its neighboring passages.
    with publish_lock if publish_lock is not None else nullcontext():
        check_memory()
        if tracked := _capture_if_tracked(store, path, key, db, processor_key):
            return tracked
        if _source_version(path) != initial:
            raise ValueError("Source changed during import. Retry the file.")
        if stage is not None and processor_key is not None and processor.cache_key != processor_key:
            raise ValueError("The embedding processor changed during import. Retry the file.")
        if unchanged:
            if stage is None:
                db.sync_document(key, previous)
            else:
                db.sync_document_record(key, record)
            return {"count": count, "unchanged": True}
        if stage is None:
            db.write(rows, replace_path=str(path))
        else:
            def records():
                for row in rows:
                    meta = row.get("metadata", {})
                    if receipt is not None:
                        meta["_import"] = receipt
                    yield dict(path=key, chunk_id=row["chunk_id"], text=row["text"],
                               embedding_text=row["embedding_text"], vector=row["vector"],
                               metadata_json=json.dumps(meta, ensure_ascii=False))

            db.replace_document_batches(key, records())
    return {"count": len(rows), "unchanged": False}
