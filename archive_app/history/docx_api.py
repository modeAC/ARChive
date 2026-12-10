"""The Word editor transports binary working copies through the shared revision writer."""
import hashlib
from io import BytesIO
from pathlib import Path
from uuid import UUID

from flask import Blueprint, current_app, jsonify, request, url_for
from itsdangerous import BadSignature, URLSafeTimedSerializer

from archive_app import import_selection
from archive_app.collection import _initial_item
from archive_app.document_metadata import PROJECT_ROOT
from archive_app.history import docx, file_writes
from archive_app.history.api import _body
from archive_app.history.store import DOCUMENT, HistoryError, Store, _receipt
from archive_app.memory_guard import check_memory


def docx_blueprint(get_db, get_processor, wake, publish_lock):
    bp = Blueprint("docx", __name__, url_prefix="/api/docx")

    def signer():
        return URLSafeTimedSerializer(current_app.secret_key, salt="archive-docx-destination")

    def source(history, session):
        try:
            document, revision = (str(UUID(v)) for v in session.split("."))
        except (ValueError, AttributeError) as exc:
            raise HistoryError(400, "invalid_session", "Reopen this Word file.") from exc
        with history.connect() as conn:
            row = conn.execute(DOCUMENT + " WHERE d.id=?", (document,)).fetchone()
        if not row or row["kind"] != "source" or Path(row["path"]).suffix.lower() != ".docx":
            raise HistoryError(422, "source_read_only", "Choose an imported DOCX.")
        if row["index_path"] in get_db().collection.hidden():
            raise HistoryError(409, "trashed", "Restore this file from Trash to edit it.")
        history.revision(document, revision)
        return dict(row), revision

    @bp.post("/edits")
    def open_file():
        data = _body(optional=("path", "document", "revision"))
        snapshot = data.pop("revision", None)
        if len(data) != 1 or not isinstance(next(iter(data.values())), str):
            raise HistoryError(400, "invalid_source", "Choose a document ID or an indexed path.")
        db = get_db()
        history = Store(db.db.uri)
        with publish_lock:
            if "document" in data:
                with history.connect() as conn:
                    row = conn.execute(
                        "SELECT index_path FROM documents WHERE id=?", (data["document"],)
                    ).fetchone()
                if not row:
                    raise HistoryError(404, "document_not_found", "Document was not found.")
                key = row["index_path"]
            else:
                key = db.indexed_path(data["path"])
            existing = history.document(key)
            if not existing and not db.read_document(key):
                raise HistoryError(404, "source_unavailable", "Choose an indexed Word file.")
            key = existing["index_path"] if existing else key
            path = Path(existing["path"]) if existing else PROJECT_ROOT / key
            if key in db.collection.hidden():
                raise HistoryError(409, "trashed", "Restore this file from Trash to edit it.")
            if path.suffix.lower() != ".docx":
                raise HistoryError(422, "source_read_only", "Choose a Word document.")
            if snapshot:
                if not existing:
                    raise HistoryError(404, "revision_not_found", "Revision was not found.")
                _, original = history.editor_snapshot(existing["id"], snapshot, docx.LIMIT)
                docx.qualify(original)
                return jsonify(editor_result(history, existing, snapshot))
            if not path.is_file() or path.resolve() != path:
                raise HistoryError(422, "source_read_only", "Choose an available DOCX file.")
            saved = history.capture_source(
                path,
                get_processor().cache_key,
                index_path=key,
                qualify=docx.qualify_stream,
                index_intent="reuse_only",
                limit=docx.LIMIT,
            )
        wake()
        return jsonify(editor_result(history, saved))

    def editor_result(history, row, snapshot=None):
        doc, base = row["id"], row["head"]
        return {
            **row,
            "disk_path": row["disk_path"] or row["path"],
            "session": f"{doc}.{base}",
            "digest": history.revision(doc, base)["digest"],
            "can_edit_docx": True,
            "can_restore_to_disk": True,
            "original_url": url_for("history.original", d=doc, r=snapshot or base),
        }

    @bp.post("/targets")
    def target():
        session = _body("session")["session"]
        history = Store(get_db().db.uri)
        row, _ = source(history, session)
        choice = import_selection.pick_save_path(Path(row["path"]).stem + " copy.docx")
        if not choice:
            return jsonify(cancelled=True)
        path = file_writes.destination(choice, ".docx")
        return jsonify(target=signer().dumps([session, str(path)]), path=str(path))

    @bp.post("/edits/<session>/save")
    def save_file(session):
        request.max_content_length = docx.LIMIT + 64 * 1024
        op = request.form.get("operation_id")
        target = request.form.get("target")
        restored_from = request.form.get("restored_from")
        upload = request.files.get("document")
        if upload is None or not op:
            raise HistoryError(400, "invalid_request", "Supply a Word file and operation ID.")
        if check_memory() < docx.LIMIT * 4:
            raise HistoryError(413, "memory_limit", "There is insufficient memory for this edit.")
        buffer = BytesIO()
        while block := upload.stream.read(min(1024**2, check_memory())):
            if buffer.tell() + len(block) > docx.LIMIT:
                raise HistoryError(413, "file_too_large", "DOCX files must fit in 32 MiB.")
            buffer.write(block)
        data = buffer.getvalue()
        payload = ["docx", session, target, hashlib.sha256(data).hexdigest()]
        if restored_from is not None:
            if not restored_from.strip():
                raise HistoryError(400, "invalid_revision", "Supply a revision ID.")
            payload.append({"restored_from": restored_from})
        db = get_db()
        history = Store(db.db.uri)
        with publish_lock:
            file_writes.recover(history)
            with history.connect() as conn:
                _, receipt = _receipt(conn, op, payload)
            if receipt is not None:
                return (
                    jsonify(editor_result(history, history.with_disk_path(receipt))),
                    201 if target else 200,
                )
            row, base = source(history, session)
            docx.qualify(data)
            processor = get_processor().cache_key
            if target is None:
                saved = history.save_docx(
                    row["id"], base, data, payload, op, processor, restored_from=restored_from
                )
            else:
                try:
                    bound, filename = signer().loads(target, max_age=900)
                except BadSignature as exc:
                    raise HistoryError(
                        409, "invalid_destination", "Choose the destination again."
                    ) from exc
                if bound != session:
                    raise HistoryError(
                        409, "invalid_destination", "Choose a destination for this document."
                    )
                path = file_writes.destination(filename, ".docx")
                _, original = history.editor_snapshot(row["id"], restored_from or base, docx.LIMIT)
                docx.qualify(original)
                if db.read_document(str(path)):
                    raise HistoryError(
                        409, "file_exists", "This path already belongs to an indexed document."
                    )
                item = _initial_item(row["index_path"], 0, row)
                item.update(db.collection.metadata().get(row["index_path"], {}))

                def prepare(conn):
                    return history.prepare_copy(conn, path, data, item["folder"], item["tags"])

                saved = file_writes.write(
                    history, op, payload, processor, prepare, limit=docx.LIMIT
                )
        wake()
        return jsonify(editor_result(history, saved)), 201 if target else 200

    return bp
