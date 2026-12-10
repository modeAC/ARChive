"""Local HTTP interface for document snapshots, Markdown pages, and saved citations."""

from pathlib import Path
from urllib.parse import quote

from flask import Blueprint, Response, jsonify, request, url_for
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from archive_app.collection import visible_pages
from archive_app.document_metadata import PROJECT_ROOT, is_page_key
from archive_app.history import docx, markdown_files, file_writes, word_projections
from archive_app.history.evidence import locate_latest, passage_window, passages, pin, read_citation, read_evidence
from archive_app.history.indexing import retry_job
from archive_app.history.passage_window import parameters
from archive_app.history.store import HistoryError, Store


def _body(*required, optional=()):
    data = request.get_json()
    if not isinstance(data, dict) or not set(required) <= data.keys() <= set(required + optional):
        raise HistoryError(400, "invalid_request", "Check the required JSON fields.")
    if "quote" in data and not isinstance(data["quote"], str):
        raise HistoryError(
            400, "invalid_quote", "Supply the selected text or omit the quote field."
        )
    for key in required:
        if key in ("start", "end"):
            if type(data[key]) is not int:
                raise HistoryError(400, "invalid_range", "Selection offsets must be integers.")
        elif not isinstance(data[key], str) or (key != "markdown" and not data[key].strip()):
            raise HistoryError(400, "invalid_request", f"Expected text for {key}.")
    for key in ("folder", "tags", "title", "markdown"):
        if key in data and data[key] is None:
            raise HistoryError(400, "invalid_" + key, f"Supply a value for {key}.")
    for key in ("revision", "restored_from"):
        if key in data and (not isinstance(data[key], str) or not data[key].strip()):
            raise HistoryError(400, "invalid_revision", "Supply a revision ID.")
    for key, value in data.items():
        if not isinstance(value, str):
            continue
        try:
            size = len(value.encode("utf-8"))
        except UnicodeEncodeError:
            raise HistoryError(400, "invalid_request", f"Expected valid UTF-8 for {key}.") from None
        if key == "markdown" and size > 1024 * 1024:
            raise HistoryError(413, "page_too_large", "Markdown must fit in 1 MiB.")
    if "path" in data and "\x00" in data["path"]:
        raise HistoryError(400, "invalid_path", "Invalid document path.")
    return data


def _revision(store, document_id, revision_id, window=None):
    revision = dict(store.revision(document_id, revision_id))
    with store.connect() as connection:
        state = connection.execute(
            """SELECT d.kind,d.path,r.default_job,j.status,j.error
               FROM revisions r JOIN documents d ON d.id=r.document_id
               LEFT JOIN jobs j ON j.revision_id=r.id WHERE r.id=? ORDER BY j.id DESC LIMIT 1""",
            (revision_id,),
        ).fetchone()
        extraction = state["default_job"]
        content = {"passages": passages(connection, extraction)} if window is None else passage_window(connection, extraction, **window)
    revision.update(
        kind=state["kind"],
        default_job=extraction,
        index_status=state["status"],
        extraction=extraction,
        extraction_status="complete" if extraction is not None else state["status"],
        error=state["error"],
        original_url=url_for("history.original", d=document_id, r=revision_id),
        **content,
    )
    if state["kind"] == "page" or Path(state["path"]).suffix.lower() == ".md":
        if revision["size"] <= markdown_files.LIMIT:
            try:
                revision["markdown"] = markdown_files.text_of(
                    b"".join(store.stream_original(document_id, revision_id))
                )
            except HistoryError:
                pass  # Older imports can still be downloaded and compared by extracted text.
    return revision


def history_blueprint(get_db, get_processor, wake, publish_lock, formats):
    bp = Blueprint("history", __name__, url_prefix="/api/history")

    def store():
        return Store(get_db().db.uri)

    def committed(result, status=200):
        wake()
        return jsonify(result), status

    @bp.errorhandler(HistoryError)
    def history_error(exc):
        return jsonify(code=exc.code, message=exc.message, **exc.details), exc.status

    @bp.errorhandler(HTTPException)
    def http_error(exc):
        return jsonify(code=exc.name.lower().replace(" ", "_"), message=exc.description), exc.code

    @bp.before_request
    def page_limit():
        if request.endpoint in {"history.new_page", "history.save", "history.save_as"}:
            request.max_content_length = 8 * 1024 * 1024

    def indexed_file(path):
        db = get_db()
        key = db.indexed_path(path)
        row = db.read_document(key)
        if not row or is_page_key(key):
            return key, None
        file = PROJECT_ROOT / key
        return key, file if file.suffix.lower() in formats else None

    @bp.get("/context")
    def context():
        path = request.args.get("path")
        if not path or "\x00" in path:
            raise HistoryError(400, "missing_path", "Supply a document path.")
        db = get_db()
        document = store().document(db.indexed_path(path))
        if document:
            file = Path(document["path"])
            caps = (
                docx.capabilities(file, document["index_path"] in db.collection.hidden(),
                                  lightweight=request.args.get("view") == "reader")
                if file.suffix.lower() == ".docx"
                else {}
            )
            return jsonify(state="tracked", **document, **caps)
        key, file = indexed_file(path)
        caps = (
            docx.capabilities(file, key in db.collection.hidden(),
                                  lightweight=request.args.get("view") == "reader")
            if file and file.suffix.lower() == ".docx"
            else {}
        )
        return jsonify(
            **caps,
            state="untracked" if file and file.is_file() else "unavailable",
            kind="source",
            title=Path(path).name,
            document_id=None,
            head=None,
            indexed_revision=None,
            indexed_extraction=None,
            index_status=None,
        )

    @bp.post("/track")
    def track():
        data = _body("path", "operation_id")
        processor = get_processor().cache_key
        with publish_lock:
            key, file = indexed_file(data["path"])
            history = store()
            if not file or not (file.is_file() or history.document(key)):
                raise HistoryError(404, "source_unavailable", "Choose a readable indexed source.")
            result = history.capture_source(file, processor, data["operation_id"], index_path=key)
        return committed(result, 201)

    @bp.post("/markdown/open")
    def open_markdown():
        data = _body("path", optional=("revision",))
        history = store()
        db = get_db()
        key = db.indexed_path(data["path"])
        with publish_lock:
            doc = history.document(key)
            if (doc["index_path"] if doc else key) in db.collection.hidden():
                raise HistoryError(409, "trashed", "Restore this document from Trash to edit it.")
            if doc and doc["kind"] == "page":
                file = Path(doc["disk_path"]) if doc["disk_path"] else None
            else:
                file = Path(doc["path"]) if doc else indexed_file(key)[1]
                if file is None or file.suffix.lower() != ".md":
                    raise HistoryError(
                        422, "source_read_only", "Choose a Markdown file in the collection."
                    )
            snapshot = data.get("revision")
            if snapshot and not doc:
                raise HistoryError(404, "revision_not_found", "Revision was not found.")
            if not snapshot and file is not None:
                markdown_files.text_of(file_writes.read_file(file, markdown_files.LIMIT))
                doc = history.capture_source(file, get_processor().cache_key, index_path=key)
            revision, original = history.editor_snapshot(
                doc["id"], snapshot or doc["head"], markdown_files.LIMIT
            )
            result = {
                **doc,
                "draft_title": revision["title"],
                "markdown": markdown_files.text_of(original),
                "disk_path": str(file) if file else None,
            }
        return jsonify(result) if snapshot else committed(result)

    @bp.post("/markdown/save-as")
    def save_as():
        data = _body(
            "path", "markdown", "operation_id", optional=("folder", "tags", "document", "revision")
        )
        if {"document", "revision"} & data.keys() and not all(
            isinstance(data.get(k), str) for k in ("document", "revision")
        ):
            raise HistoryError(400, "invalid_revision", "Provide a document and revision ID.")
        history = store()
        target = str(file_writes.destination(data["path"], ".md"))
        db = get_db()
        with publish_lock:
            if not history.document(target) and db.read_document(target):
                raise HistoryError(
                    409, "file_exists", "This path already belongs to an imported document."
                )
            result = history.save_as(**data, processor=get_processor().cache_key)
        return committed(result, 201)

    @bp.get("/pages")
    def pages():
        return jsonify(visible_pages(get_db()))

    @bp.post("/pages")
    def new_page():
        data = _body("title", "markdown", "operation_id", optional=("folder", "tags"))
        return committed(store().create_page(**data, processor=get_processor().cache_key), 201)

    @bp.post("/documents/<d>/save")
    def save(d):
        data = _body("base", "operation_id", optional=("title", "markdown", "restored_from"))
        if "markdown" not in data and "title" not in data:
            raise HistoryError(400, "invalid_request", "Supply Markdown or a page title.")
        data.setdefault("markdown", None)
        return committed(store().save_page(d, **data, processor=get_processor().cache_key))

    @bp.post("/documents/<d>/restore")
    def restore(d):
        data = _body("base", "revision", "operation_id")
        result = store().restore_page(
            d, data["base"], data["revision"], data["operation_id"], get_processor().cache_key
        )
        return committed(result)

    @bp.get("/documents/<d>/revisions")
    def revisions(d):
        return jsonify(store().revisions(d))

    @bp.get("/documents/<d>/revisions/<r>")
    def revision(d, r):
        return jsonify(_revision(store(), d, r, parameters()))

    @bp.get("/documents/<d>/revisions/<r>/original")
    def original(d, r):
        history = store()
        rev = history.revision(d, r)
        with history.connect() as connection:
            doc = connection.execute("SELECT kind FROM documents WHERE id=?", (d,)).fetchone()
        name = rev["title"] + (".md" if doc["kind"] == "page" else "")
        response = Response(history.stream_original(d, r), mimetype="application/octet-stream")
        response.content_length = rev["size"]
        response.headers.set(
            "Content-Disposition",
            "attachment",
            filename=secure_filename(name) or "document",
            **{"filename*": "UTF-8''" + quote(name, safe="")},
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @bp.get("/documents/<d>/compare")
    def compare(d):
        history = store()
        ids = [request.args.get(key) for key in ("from", "to")]
        if not all(ids):
            raise HistoryError(400, "missing_revision", "Supply both revision IDs.")
        with history.connect() as conn:
            doc = conn.execute("SELECT path FROM documents WHERE id=?", (d,)).fetchone()
        if doc and Path(doc["path"]).suffix.lower() == ".docx":
            before, after = (history.revision(d, revision) for revision in ids)
            try:
                comparison = word_projections.revision_diff(history, before, after)
            except word_projections.ProjectionUnavailable as exc:
                raise HistoryError(422, "word_comparison_unavailable", str(exc)) from exc
            return jsonify(
                **{"from": ids[0], "to": ids[1]},
                source="docx",
                status="complete",
                extractions=[before["default_job"], after["default_job"]],
                bytes_changed=before["digest"] != after["digest"],
                **comparison,
            )
        revisions = [_revision(history, d, rev) for rev in ids]
        result = {"from": ids[0], "to": ids[1], "extractions": [r["extraction"] for r in revisions]}
        texts = []
        for rev in revisions:
            if "markdown" in rev:
                text = rev["markdown"]
            elif rev["extraction"] is None:
                return jsonify(
                    **result,
                    status="unavailable",
                    revision=rev["id"],
                    extraction_status=rev["extraction_status"],
                )
            else:
                text = "\n".join(p["text"] for p in rev["passages"])
            texts.append(text.splitlines(keepends=True))
        return jsonify(
            **result,
            status="complete",
            bytes_changed=revisions[0]["digest"] != revisions[1]["digest"],
            hunks=word_projections.diff_hunks(*texts),
        )

    @bp.get("/evidence/<ref>")
    def evidence(ref):
        return jsonify(read_evidence(store(), ref, parameters()))

    @bp.post("/citations")
    def citation_create():
        data = _body("evidence_ref", "start", "end", "operation_id", optional=("quote",))
        return (
            jsonify(
                pin(
                    store(),
                    data["evidence_ref"],
                    data["start"],
                    data["end"],
                    data.get("quote"),
                    data["operation_id"],
                )
            ),
            201,
        )

    @bp.get("/citations/<c>")
    def citation(c):
        return jsonify(read_citation(store(), c, parameters()))

    @bp.get("/citations/<c>/latest")
    def latest(c):
        return jsonify(locate_latest(store(), c))

    @bp.post("/documents/<d>/revisions/<r>/retry")
    def retry(d, r):
        data = _body("operation_id")
        return committed(retry_job(store(), d, r, data["operation_id"]))

    return bp
