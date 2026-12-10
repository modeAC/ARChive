"""Pin exact frozen text and locate the same wording in the latest extraction."""

import json
import re
from bisect import bisect_right
from uuid import uuid4

from archive_app.history.store import HistoryError, run_operation

CONTEXT = 48


def _existing_store(store):
    if not store.path.exists():
        raise HistoryError(404, "not_found", "This archive has no saved evidence.")
    return store.connect()


def passages(conn, extraction, *, where="", values=(), limit=-1, descending=False):
    rows = conn.execute(
        "SELECT ref, chunk_id, text, metadata_json FROM passages WHERE job_id = ? " + where
        + (" ORDER BY position DESC LIMIT ?" if descending else " ORDER BY position LIMIT ?"),
        (extraction, *values, limit),
    )
    result = []
    for row in rows:
        metadata = json.loads(row["metadata_json"])
        location = {
            k: v
            for k, v in metadata.items()
            if k in ("headings", "items", "locations", "location", "page", "page_no")
        }
        result.append(
            dict(
                evidence_ref=row["ref"],
                chunk_id=row["chunk_id"],
                text=row["text"],
                location=location,
            )
        )
    return result


def passage_window(conn, extraction, *, limit, mode="anchor", anchor=None, generation=None):
    from archive_app.history.passage_window import envelope

    version = str(extraction)
    if generation is not None and generation != version:
        raise HistoryError(409, "stale_window", "The saved extraction changed. Reload this passage.")
    if not limit or extraction is None:
        return envelope([], False, False, version, "evidence_ref")
    pivot = 0
    if anchor is not None:
        row = conn.execute("SELECT position FROM passages WHERE job_id=? AND ref=?", (extraction, anchor)).fetchone()
        if row is None:
            raise HistoryError(404, "not_found", "The saved passage was not found in this extraction.")
        pivot = row[0]
    before, after = pivot, pivot
    if mode == "before":
        upper = passages(conn, extraction, where="AND position < ?", values=(pivot,),
                         limit=limit + 1, descending=True)
        return envelope(list(reversed(upper[:limit])), len(upper) > limit, True, version, "evidence_ref")
    if mode == "anchor":
        count = conn.execute("SELECT count(*) FROM passages WHERE job_id=? AND position>=?",
                             (extraction, pivot)).fetchone()[0]
        after = max(0, pivot - max(limit // 2, limit - count))
        before = after
    else:
        after += 1
    rows = passages(conn, extraction, where="AND position >= ?", values=(after,), limit=limit + 1)
    return envelope(rows[:limit], before > 0 or mode == "after", len(rows) > limit, version, "evidence_ref")


def _read_evidence(conn, ref, window=None):
    row = conn.execute(
        """SELECT d.id AS document, d.kind, r.title, d.index_path AS path, d.head,
                  r.id AS revision, r.ordinal, j.id AS extraction, p.ref AS evidence_ref
           FROM passages p JOIN jobs j ON j.id = p.job_id
           JOIN revisions r ON r.id = j.revision_id JOIN documents d ON d.id = r.document_id
           WHERE p.ref = ? AND j.frozen = 1""",
        (ref,),
    ).fetchone()
    if row is None:
        raise HistoryError(404, "not_found", "The saved passage was not found.")
    if window is None:
        return {**row, "passages": passages(conn, row["extraction"])}
    if window.get("anchor") is None:
        window = {**window, "anchor": ref}
    return {**row, **passage_window(conn, row["extraction"], **window)}


def read_evidence(store, ref, window=None):
    with _existing_store(store) as conn:
        return _read_evidence(conn, ref, window)


def pin(store, ref, start, end, quote, operation_id):
    with _existing_store(store) as conn:
        conn.execute("BEGIN IMMEDIATE")

        def insert_citation():
            row = conn.execute(
                """SELECT p.text FROM passages p JOIN jobs j ON j.id = p.job_id
                   WHERE p.ref = ? AND j.frozen = 1""",
                (ref,),
            ).fetchone()
            if row is None:
                raise HistoryError(404, "not_found", "The saved passage was not found.")
            text = row["text"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise HistoryError(400, "invalid_range", "Select a range inside the saved passage.")
            selected = text[start:end]
            if quote is not None and quote != selected:
                raise HistoryError(
                    400, "quote_mismatch", "The selection differs from the saved text."
                )
            citation = str(uuid4())
            conn.execute(
                "INSERT INTO citations(id,ref,start,end,quote,prefix,suffix) VALUES (?,?,?,?,?,?,?)",
                (
                    citation,
                    ref,
                    start,
                    end,
                    selected,
                    text[max(0, start - CONTEXT) : start],
                    text[end : end + CONTEXT],
                ),
            )
            return {"citation": citation}

        return run_operation(conn, operation_id, ["pin", ref, start, end, quote], insert_citation)


def _citation(conn, citation_id):
    row = conn.execute("SELECT * FROM citations WHERE id = ?", (citation_id,)).fetchone()
    if row is None:
        raise HistoryError(404, "not_found", "The citation was not found.")
    return row


def read_citation(store, citation_id, window=None):
    with _existing_store(store) as conn:
        row = _citation(conn, citation_id)
        return {
            **_read_evidence(conn, row["ref"], window),
            "citation": row["id"],
            "start": row["start"],
            "end": row["end"],
            "quote": row["quote"],
        }


def _quote_ranges(text, citation):
    # Keep only boundaries where collapsing whitespace changed the offset.
    boundaries = []
    removed = [0]

    def whitespace(match):
        extra = len(match[0]) - 1
        if extra:
            removed.append(removed[-1] + extra)
            boundaries.append(match.end() - removed[-1])
        return " "

    normalized = re.sub(r"\s+", whitespace, text)
    quote, prefix, suffix = (
        re.sub(r"\s+", " ", citation[k]) for k in ("quote", "prefix", "suffix")
    )
    start = normalized.find(quote)
    while start >= 0:
        end = start + len(quote)
        score = int(bool(prefix.strip()) and normalized.endswith(prefix, 0, start))
        score += int(bool(suffix.strip()) and normalized.startswith(suffix, end))
        yield (
            start + removed[bisect_right(boundaries, start)],
            end + removed[bisect_right(boundaries, end)],
            score,
        )
        start = normalized.find(quote, start + 1)


def _matches(rows, citation):
    offsets = []
    position = 0
    for row in rows:
        offsets.append(position)
        position += len(row["text"]) + 1

    text = "\n".join(row["text"] for row in rows)
    matches = []
    best = -1
    for start, end, score in _quote_ranges(text, citation):
        if score < best:
            continue
        first = bisect_right(offsets, start) - 1
        stop = bisect_right(offsets, end - 1)
        segments = []
        for index in range(first, stop):
            row = rows[index]
            passage = row["text"]
            left = max(0, start - offsets[index])
            right = min(end - offsets[index], len(passage))
            if left < right:
                segments.append(
                    dict(
                        evidence_ref=row["evidence_ref"],
                        chunk_id=row["chunk_id"],
                        start=left,
                        end=right,
                        context=passage[max(0, left - CONTEXT) : right + CONTEXT],
                        location=row["location"],
                    )
                )
        if segments:
            if score > best:
                matches.clear()
                best = score
            matches.append(segments)
    return matches


def locate_latest(store, citation_id):
    with _existing_store(store) as conn:
        conn.execute("BEGIN")
        citation = _citation(conn, citation_id)
        latest = conn.execute(
            """SELECT d.head, latest.id AS extraction, latest.frozen
               FROM passages p JOIN jobs original ON original.id = p.job_id
               JOIN revisions r ON r.id = original.revision_id
               JOIN documents d ON d.id = r.document_id
               JOIN jobs latest ON latest.revision_id = d.head
               WHERE p.ref = ? ORDER BY latest.id DESC LIMIT 1""",
            (citation["ref"],),
        ).fetchone()
        result = {"head": latest["head"], "matches": [], "status": "unavailable"}
        if not latest["frozen"]:
            return result
        rows = passages(conn, latest["extraction"])
    matches = _matches(rows, citation)
    result["matches"] = matches
    result["status"] = "missing" if not matches else "unique" if len(matches) == 1 else "ambiguous"
    return result
