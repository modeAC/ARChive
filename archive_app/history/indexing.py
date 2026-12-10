"""Convert committed originals and publish the desired frozen extraction to Lance."""

import json
import logging
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from archive_app.embedding_worker import EmbeddingUnavailable
from archive_app.document_metadata import chunk_metadata, file_language
from archive_app.history import docx, word_index, word_projections
from archive_app.history.store import HistoryError, Store, run_operation
from archive_app.importer import _previous_vectors
from archive_app.memory_guard import check_memory
from config import config

# The local server owns one worker. Serializing direct calls also makes a leftover
# running job safe to reclaim after process interruption.
_worker_lock = Lock()


def _claim(store, after):
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = conn.execute(
            """SELECT j.id, j.frozen, j.revision_id, r.digest, r.document_id,
                      r.source_birthtime, r.source_mtime, d.path, d.index_path, d.kind,
                      published.revision_id AS indexed_revision
               FROM jobs j JOIN revisions r ON r.id=j.revision_id
               JOIN documents d ON d.id=r.document_id
               LEFT JOIN jobs published ON published.id=d.indexed_job
               WHERE j.id > ? AND j.status IN ('pending','running') ORDER BY j.id LIMIT 1""",
            (after,),
        ).fetchone()
        if job:
            conn.execute("UPDATE jobs SET status='running',error=NULL WHERE id=?", (job["id"],))
        return job


def _freeze(store, db, job, processor):
    check_memory()
    is_page = job["kind"] == "page"
    basename = "page.md" if is_page else Path(job["path"]).name
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / basename
        with snapshot.open("wb") as dest:
            for block in store.stream_original(job["document_id"], job["revision_id"]):
                dest.write(block)
        key = processor.cache_key
        empty_page = (
            snapshot.suffix.lower() == ".md"
            and snapshot.stat().st_size <= 1024 * 1024
            and not snapshot.read_text(encoding="utf-8-sig", errors="replace").strip()
        )
        rows = []
        if not empty_page:
            is_word = snapshot.suffix.lower() == ".docx"
            rows = None
            if is_word:
                revision = store.revision(job["document_id"], job["revision_id"])
                try:
                    if revision["parent"]:
                        parent = store.revision(job["document_id"], revision["parent"])
                        word_projections.revision_diff(store, parent, revision, snapshot)
                    if getattr(processor, "supports_docx_pages", False) is True:
                        if not revision["parent"]:
                            rows = word_index.reuse_matching_rows(
                                db, job["index_path"], revision["digest"], key
                            ) or None
                        if rows is None:
                            vectors = _previous_vectors(db, job["index_path"], key) if key else {}
                            rows = word_index.build_rows(
                                store, db, job, revision, snapshot, processor, key, vectors
                            )
                except word_projections.ProjectionUnavailable as exc:
                    logging.info(
                        "Using full Word extraction for revision %s: %s",
                        job["revision_id"],
                        exc,
                    )
            if rows is None:
                vectors = _previous_vectors(db, job["index_path"], key) if key else {}
                rows = processor.process_document(str(snapshot), cached_vectors=vectors)
            if not rows:
                empty_word = (
                    is_word
                    and snapshot.stat().st_size <= docx.LIMIT
                    and not docx.qualify(snapshot.read_bytes())
                )
                if not empty_word:
                    raise ValueError("No readable passages found.")
            if rows and processor.cache_key != key:
                raise EmbeddingUnavailable("The embedding processor changed while indexing.")
        lang = file_language(snapshot) if rows and not is_page else None

    receipt = {"processor": key, "sha256": job["digest"], "count": len(rows)}
    timestamps = {"created": job["source_birthtime"], "modified": job["source_mtime"]}
    check_memory()
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for position, row in enumerate(rows):
            chunk_id = row["chunk_id"]
            if not chunk_id or not isinstance(chunk_id, str):
                raise ValueError("Expected a nonempty passage ID.")
            ref = f"{job['id']}:{chunk_id}:{job['revision_id']}"
            metadata = dict(row.get("metadata") or {})
            metadata.update(
                source=job["path"], evidence_ref=ref, extraction_id=job["id"], _snapshot=timestamps
            )
            if lang:
                metadata.setdefault("language", lang)
            if key is not None:
                metadata["_import"] = receipt
            vector = np.asarray(row["vector"], dtype="<f4")
            if vector.shape != (config.embedding_dimensions,):
                raise ValueError("Incorrect embedding dimensions for the search index.")
            conn.execute(
                """INSERT INTO passages(ref,job_id,chunk_id,text,metadata_json,position,
                                        embedding_text,vector) VALUES (?,?,?,?,?,?,?,?)""",
                (
                    ref,
                    job["id"],
                    chunk_id,
                    row["text"],
                    json.dumps(metadata, ensure_ascii=False),
                    position,
                    row["embedding_text"],
                    vector.tobytes(),
                ),
            )
        # The server's model may have changed since the job was requested.
        conn.execute("UPDATE jobs SET frozen=1,processor=? WHERE id=?", (key, job["id"]))
        conn.execute(
            "UPDATE revisions SET default_job=COALESCE(default_job,?) WHERE id=?",
            (job["id"], job["revision_id"]),
        )


def _replace(db, conn, job):
    key = job["index_path"]
    if job["frozen"]:  # A prior worker may already have published these rows.
        previous = db.catalog_chunks(key)
        previous_refs = {
            row["chunk_id"]: chunk_metadata(row["metadata_json"]).get("evidence_ref")
            for row in previous
        }
        expected_refs = dict(
            conn.execute("SELECT chunk_id,ref FROM passages WHERE job_id=?", (job["id"],))
        )
        if expected_refs == previous_refs and (previous or db.read_document(key)):
            db.sync_document(key, previous)
            return
    rows = []
    for row in conn.execute(
        "SELECT * FROM passages WHERE job_id=? ORDER BY position", (job["id"],)
    ):
        rows.append(
            dict(
                path=key,
                chunk_id=row["chunk_id"],
                text=row["text"],
                embedding_text=row["embedding_text"],
                metadata=json.loads(row["metadata_json"]),
                vector=np.frombuffer(row["vector"], dtype="<f4"),
            )
        )
    db.write(rows, replace_path=key)


def _publish(store, db, job, publish_lock):
    with publish_lock if publish_lock is not None else nullcontext(), store.connect() as conn:
        # Hold the generation check through Lance publication and acknowledgement;
        # a page save from a different browser tab may otherwise advance the head.
        conn.execute("BEGIN IMMEDIATE")
        desired = conn.execute(
            """SELECT max(j.id) FROM documents d JOIN jobs j ON j.revision_id=d.head
               WHERE d.id=?""",
            (job["document_id"],),
        ).fetchone()[0]
        if job["id"] == desired:
            check_memory()
            _replace(db, conn, job)
            conn.execute(
                "UPDATE documents SET indexed_job=? WHERE id=?", (desired, job["document_id"])
            )
        conn.execute("UPDATE jobs SET status='complete',error=NULL WHERE id=?", (job["id"],))
        conn.execute(
            "UPDATE passages SET vector=NULL,embedding_text=NULL WHERE job_id=?", (job["id"],)
        )


def drain_jobs(db, processor, publish_lock=None):
    """Return False on memory pressure so the worker can resume other jobs after a delay."""
    store = Store(db.db.uri)
    if not store.path.is_file():
        return True
    deferred = False
    with _worker_lock:
        after = 0
        while job := _claim(store, after):
            after = job["id"]
            try:
                if not job["frozen"]:
                    _freeze(store, db, job, processor)
                _publish(store, db, job, publish_lock)
            except (EmbeddingUnavailable, MemoryError) as exc:
                with store.connect() as conn:
                    conn.execute(
                        "UPDATE jobs SET status='pending',error=? WHERE id=?",
                        (str(exc), job["id"]),
                    )
                if isinstance(exc, word_projections.ProjectionDeferred):
                    deferred = True
                    continue
                return False
            except Exception as exc:
                logging.exception("Indexing failed for revision %s", job["revision_id"])
                with store.connect() as conn:
                    conn.execute(
                        "UPDATE jobs SET status='failed',error=? WHERE id=?",
                        (str(exc) or type(exc).__name__, job["id"]),
                    )
                if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                    return False
    return not deferred


def retry_job(store, document_id, revision_id, operation_id):
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")

        def retry():
            job = conn.execute(
                """SELECT d.head,j.id,j.status FROM jobs j JOIN revisions r ON r.id=j.revision_id
                   JOIN documents d ON d.id=r.document_id WHERE d.id=? AND r.id=?
                   ORDER BY j.id DESC LIMIT 1""",
                (document_id, revision_id),
            ).fetchone()
            if not job:
                raise HistoryError(404, "revision_not_found", "Revision not found.")
            conn.execute(
                "UPDATE jobs SET status='pending',error=NULL WHERE revision_id=? AND status='failed'",
                (revision_id,),
            )
            return dict(
                document_id=document_id,
                head=job["head"],
                extraction_id=job["id"],
                index_status="pending" if job["status"] == "failed" else job["status"],
            )

        return run_operation(conn, operation_id, ["retry", document_id, revision_id], retry)
