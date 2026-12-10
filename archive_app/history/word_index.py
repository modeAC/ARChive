"""Rebuild the rendered pages around a Word edit and reuse verified page chunks."""

import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from archive_app.document_metadata import chunk_metadata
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


def _previous_chunks(db, key, baseline, processor_key):
    pages = defaultdict(list)
    for row in reuse_matching_rows(db, key, baseline["digest"], processor_key):
        metadata = row["metadata"]
        page = metadata.get("page_no")
        if metadata.get("word_chunk_format") != _PAGE_FORMAT or type(page) is not int or page < 1:
            return {}
        pages[page - 1].append(row)
    return pages


def build_rows(store, db, job, revision, snapshot, processor, processor_key, vectors):
    """Return page chunks in reading order, or raise to use the full Word pipeline."""
    after = list(_with_headings(word_projections.snapshot_pages(store, revision, snapshot)))
    matching, prior = {}, {}
    if processor_key is not None and job["indexed_revision"]:
        baseline = store.revision(job["document_id"], job["indexed_revision"])
        prior = _previous_chunks(db, job["index_path"], baseline, processor_key)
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

    rows = []
    for index, chunks in sorted(ordered.items()):
        for chunk in chunks:
            metadata = dict(chunk.get("metadata") or {})
            # The Markdown processing stage has no Word locations of its own.
            metadata.pop("items", None)
            metadata.pop("language", None)
            metadata.update(page_no=index + 1, word_chunk_format=_PAGE_FORMAT)
            rows.append({**chunk, "chunk_id": f"c{len(rows)}", "metadata": metadata})
    return rows
