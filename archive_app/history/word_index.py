"""Rebuild the rendered pages around a Word edit and reuse verified page chunks."""

import re
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import batched
from pathlib import Path

from archive_app.archive_db import _literal
from archive_app.document_metadata import chunk_metadata
from archive_app.index_staging import BATCH, StagedRows
from archive_app.history import word_projections

_OVERLAP = 2
_PAGE_FORMAT = f"{word_projections.PAGE_LAYOUT_KEY}:chunks-v1"
_HEADING = re.compile(r"^(#{1,6})[ \t]+\S.*$", re.MULTILINE)


def _with_headings(pages):
    headings = []
    for page in pages:
        yield page, tuple(headings)
        for match in _HEADING.finditer(page):
            level = len(match[1])
            while headings and level <= len(headings[-1].split(maxsplit=1)[0]):
                headings.pop()
            # A malformed heading must not multiply a document-sized line across pages.
            headings.append(match[0][:1024])


def _unchanged_outside_windows(before, after):
    """Map new pages to old positions when the page and inherited headings match."""
    affected = set()
    matching = {}
    for tag, i, _, k, end in SequenceMatcher(None, before, after).get_opcodes():
        if tag == "equal":
            matching.update((k + n, i + n) for n in range(end - k))
        else:
            # A deletion has no replacement page; use surviving pages beside the gap.
            start, stop = (k - 1, k + 1) if k == end else (k, end)
            affected.update(range(max(0, start - _OVERLAP), min(len(after), stop + _OVERLAP)))
    return {new: old for new, old in matching.items() if new not in affected}


def reuse_matching_rows(db, key, digest, processor_key):
    if not processor_key:
        return []
    columns = ["chunk_id", "text", "embedding_text", "vector", "metadata_json"]
    data = db.document_chunks(key, columns)
    receipt = {"count": data.num_rows, "sha256": digest, "processor": processor_key}
    rows = []
    for chunk_id, raw_text, input_text, vector, encoded_meta in zip(*data.columns, strict=True):
        metadata = chunk_metadata(encoded_meta.as_py())
        if metadata.get("_import") != receipt:
            return []
        chunk = chunk_id.as_py()
        try:
            index = int(chunk.removeprefix("c"))
        except (AttributeError, ValueError):
            return []
        rows.append((index, dict(
            chunk_id=chunk, text=raw_text.as_py(), embedding_text=input_text.as_py(),
            vector=vector.values.to_numpy(), metadata=metadata,
        )))
    return [row for _, row in sorted(rows, key=lambda item: item[0])]


def stage_matching_rows(db, key, digest, processor_key, stage):
    if not processor_key or processor_key.startswith("pending:"):
        return None
    table = db.db.open_table("chunks")
    table.checkout(table.version)
    match = f"path = {_literal(key)}"
    count = table.count_rows(match)
    if not count:
        return None
    receipt = {"count": count, "sha256": digest, "processor": processor_key}
    ids = []
    query = table.search().where(match).select(["chunk_id", "metadata_json"]).limit(None)
    for batch in query.to_batches(batch_size=BATCH):
        for row in batch.to_pylist():
            if chunk_metadata(row["metadata_json"]).get("_import") != receipt:
                return None
            ids.append(row["chunk_id"])
    stage.write(_read_page_rows(table, key, ids))
    return stage


def _prior_ids(table, key, digest, processor_key):
    query = table.search().where(f"path = {_literal(key)}")
    receipt = {"count": table.count_rows(f"path = {_literal(key)}"), "sha256": digest,
               "processor": processor_key}
    pages = defaultdict(list)
    for batch in query.select(["chunk_id", "metadata_json"]).limit(None).to_batches(batch_size=BATCH):
        for row in batch.to_pylist():
            metadata = chunk_metadata(row["metadata_json"])
            page = metadata.get("page_no")
            if (metadata.get("_import") != receipt or metadata.get("word_chunk_format") != _PAGE_FORMAT
                    or type(page) is not int or page < 1):
                return {}
            pages[page - 1].append(row["chunk_id"])
    return pages


def _read_page_rows(table, key, ids):
    for block in batched(sorted(ids, key=lambda cid: int(cid.removeprefix("c"))), BATCH):
        match = ", ".join(map(_literal, block))
        query = table.search().where(f"path = {_literal(key)} AND chunk_id IN ({match})")
        rows = query.select(["chunk_id", "text", "embedding_text", "vector", "metadata_json"]).limit(len(block)).to_list()
        lookup = {row["chunk_id"]: row for row in rows}
        for cid in block:
            row = lookup[cid]
            row["metadata"] = chunk_metadata(row.pop("metadata_json"))
            yield row


def _previous_chunks(db, key, baseline, processor_key):
    pages = defaultdict(list)
    for row in reuse_matching_rows(db, key, baseline["digest"], processor_key):
        metadata = row["metadata"]
        page = metadata.get("page_no")
        if metadata.get("word_chunk_format") != _PAGE_FORMAT or type(page) is not int or page < 1:
            return {}
        pages[page - 1].append(row)
    return pages


def build_rows(store, db, job, revision, snapshot, processor, processor_key, vectors, *, stage=None):
    """Return page chunks in reading order, or raise to use the full Word pipeline."""
    after = list(_with_headings(word_projections.snapshot_pages(store, revision, snapshot)))
    matching, prior = {}, {}
    table = None
    key = job["index_path"]
    if processor_key is not None and job["indexed_revision"]:
        baseline = store.revision(job["document_id"], job["indexed_revision"])
        if stage is None:
            prior = _previous_chunks(db, key, baseline, processor_key)
        else:
            table = db.db.open_table("chunks")
            table.checkout(table.version)
            prior = _prior_ids(table, key, baseline["digest"], processor_key)
        if prior:
            try:
                before = list(_with_headings(word_projections.snapshot_pages(store, baseline)))
            except word_projections.ProjectionUnavailable:
                pass  # The current revision can still establish a new page-aware baseline.
            else:
                matching = _unchanged_outside_windows(before, after)

    rebuild, ordered = {}, {}
    for index, (page, headings) in enumerate(after):
        if not page.strip():
            continue
        old = matching.get(index)
        if old in prior:
            ordered[index] = prior[old]
        else:
            page_file = Path(snapshot).with_name(f"rendered-page-{index}.md")
            content = "\n\n".join((*headings, page))
            page_file.write_text(content, encoding="utf-8")
            rebuild[index] = str(page_file)
    if stage is not None:
        def staged_pages():
            for index in sorted(ordered.keys() | rebuild.keys()):
                if index in ordered:
                    chunks = _read_page_rows(table, key, ordered[index])
                else:
                    page = StagedRows(Path(stage.path).with_name(f"page-{index}.sqlite"))
                    chunks = processor.stage_document(rebuild[index], page, db.db.uri, key, processor_key,
                                                      cache_path=stage.path + ".cache")
                    if not len(chunks):
                        raise word_projections.ProjectionUnavailable("A rendered Word page could not be indexed.")
                yield index, chunks

        try:
            stage.write(_ordered_rows(staged_pages()))
        except word_projections.ProjectionUnavailable:
            Path(stage.path + ".cache").unlink(missing_ok=True)
            raise
        return stage

    if rebuild:
        process_many = getattr(processor, "process_documents", None)
        if process_many:
            rebuilt = process_many(list(rebuild.values()), cached_vectors=vectors)
        else:
            rebuilt = [
                processor.process_document(path, cached_vectors=vectors)
                for path in rebuild.values()
            ]
        for index, chunks in zip(rebuild, rebuilt, strict=True):
            if not chunks:
                raise word_projections.ProjectionUnavailable(
                    "A rendered Word page could not be indexed."
                )
            ordered[index] = chunks

    return list(_ordered_rows(sorted(ordered.items())))


def _ordered_rows(pages):
    position = 0
    for index, chunks in pages:
        for chunk in chunks:
            metadata = dict(chunk.get("metadata") or {})
            metadata.pop("items", None)
            metadata.pop("language", None)
            metadata.update(page_no=index + 1, word_chunk_format=_PAGE_FORMAT)
            yield {**chunk, "chunk_id": f"c{position}", "metadata": metadata}
            position += 1
