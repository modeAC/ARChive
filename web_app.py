import atexit
import json
import logging
import secrets
from contextlib import nullcontext
from functools import cache
from http.client import HTTPException as HTTPClientError
from pathlib import Path
from threading import Event, Lock, Thread
from urllib.request import urlopen

from flask import (
    Flask,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.exceptions import HTTPException

from archive_app.archive_db import VectorHandler
from archive_app.catalog_search import IncompleteCatalogSelection, InvalidCatalogDate
from archive_app.collection import collection_blueprint, place_import, validate_folder
from archive_app.document_llm import local_chat_model
from archive_app.document_metadata import display_filename, is_page_key
from archive_app.embedding import Embedder
from archive_app.embedding_worker import EmbeddingUnavailable, ManagedEmbedder
from archive_app.history.api import history_blueprint
from archive_app.history.passage_window import parameters
from archive_app.history.docx_api import docx_blueprint
from archive_app.history.evidence import read_citation
from archive_app.history.indexing import drain_jobs, heavy_work
from archive_app.history.store import HistoryError, Store
from archive_app.import_selection import import_entries, pick_paths, source_paths
from archive_app.importer import import_file
from archive_app.memory_guard import check_memory
from archive_app.retrieval import keyword_search, vector_search
from config import config, profile_name

ROOT = Path(__file__).resolve().parent
FORMATS = {".pdf", ".docx", ".md", ".txt"}
app = Flask(__name__)
app.config.update(
    SECRET_KEY=secrets.token_hex(32),
    TRUSTED_HOSTS=["localhost", "127.0.0.1"],
    MAX_CONTENT_LENGTH=64 * 1024,
    SESSION_COOKIE_SAMESITE="Strict",
)
model_lock = Lock()
job_lock = Lock()
job = {"running": False, "files": [], "current": "", "total": 0}
conversations = {}


@cache
def db():
    return VectorHandler()


@cache
def embedder():
    if app.config.get("MANAGED_EMBEDDINGS") and hasattr(Embedder, "model"):
        return ManagedEmbedder(on_ready=wake_history)
    return Embedder(model_lock=model_lock)


@cache
def model():
    return local_chat_model()


history_event = Event()
history_worker_lock = Lock()
history_thread = None


def _history_worker(index, processor):
    retry_after = None
    while True:
        history_event.wait(retry_after)
        history_event.clear()
        try:
            if retry_after:
                check_memory()
            with _indexing(processor):
                drained = drain_jobs(index, processor, publish_lock=model_lock)
            paused = isinstance(processor, ManagedEmbedder) and processor.status()["state"] != "ready"
            retry_after = None if drained or paused else 5
        except MemoryError:
            retry_after = 5
        except Exception:
            app.logger.exception("History indexing interrupted; queued work is durable")
            retry_after = None


def wake_history():
    global history_thread
    with history_worker_lock:
        if history_thread is None:
            history_thread = Thread(target=_history_worker, args=(db(), embedder()), daemon=True)
            history_thread.start()
        history_event.set()


@cache
def resume_history():
    from archive_app.history.file_writes import recover

    history = Store(config.database_path)
    if history.path.is_file():
        recover(history)
        wake_history()


app.register_blueprint(
    history_blueprint(lambda: db(), lambda: embedder(), lambda: wake_history(), model_lock, FORMATS)
)


app.register_blueprint(docx_blueprint(lambda: db(), lambda: embedder(), lambda: wake_history(), model_lock))


@app.route("/api/embeddings", methods=["GET", "POST"])
def embedding_status():
    encoder = embedder()
    if request.method == "POST":
        data = request.get_json()
        if not isinstance(data, dict) or data.keys() != {"enabled"} or type(data["enabled"]) is not bool:
            abort(400, "Choose whether to enable embeddings.")
        if not isinstance(encoder, ManagedEmbedder):
            abort(503, "Embedding controls require the managed web server.")
        status = encoder.set_enabled(data["enabled"])
    elif isinstance(encoder, ManagedEmbedder):
        status = encoder.status()
    else:
        # Imported apps and test fixtures can provide an in-process encoder.
        status = {"enabled": True, "state": "ready"}
    return jsonify(status), {"Cache-Control": "no-store"}


@app.get("/api/model-status")
def model_status():
    base = config.chat_base_url.rstrip("/").removesuffix("/v1")
    try:
        with urlopen(base + "/health", timeout=2) as response:
            payload = json.load(response)
            online = isinstance(payload, dict) and payload.get("status") == "ok"
    except (OSError, ValueError, HTTPClientError):
        online = False
    return jsonify(online=online), {"Cache-Control": "no-store"}


def document_rows(path):
    escaped = path.replace("'", "''")
    rows = (
        db()
        .chunks.search()
        .where(f"path = '{escaped}'")
        .select(["chunk_id", "text"])
        .limit(None)
        .to_list()
    )
    if not rows:
        tracked = Store(db().db.uri).document(path)
        if not tracked or tracked["index_path"] != path:
            abort(404, "Document is no longer in the index.")
    return sorted(rows, key=lambda row: int(row["chunk_id"].removeprefix("c")))


def library():
    return db().path_counts()


app.register_blueprint(collection_blueprint(lambda: db(), lambda: library()))


def transcript(agent):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    turns = []
    calls = {}
    for message in agent.history:
        if isinstance(message, HumanMessage):
            calls.clear()
            turns.append({"query": message.text, "answer": "", "hits": [], "search_tools": []})
        elif isinstance(message, AIMessage) and message.tool_calls:
            calls.update((call["id"], call["name"]) for call in message.tool_calls)
        elif isinstance(message, ToolMessage):
            if message.content.startswith("["):
                name = calls.pop(message.tool_call_id, None)
                if name:
                    turns[-1]["search_tools"].append(name)
                passages = json.loads(message.content)
                if message.artifact is None:
                    turns[-1]["hits"].extend(passages)
                else:
                    # A fallback can replace passages in the preceding vector message.
                    visible = {
                        (p["path"], cid)
                        for p in passages
                        for cid in p.get("chunk_ids", [p["chunk_id"]])
                    }
                    selected = [
                        h for h in message.artifact if (h["path"], h["chunk_id"]) in visible
                    ]
                    turns[-1]["hits"] = selected + turns[-1]["hits"]
        elif isinstance(message, AIMessage) and not message.tool_calls:
            turns[-1]["answer"] = message.text
            if "catalog" in message.additional_kwargs:
                turns[-1]["search_tools"].append("search_documents")
                turns[-1]["catalog"] = message.additional_kwargs["catalog"]
            if "verified_chunk" in message.additional_kwargs:
                turns[-1]["citation"] = {
                    "path": message.additional_kwargs["verified_source"],
                    "chunk_id": message.additional_kwargs["verified_chunk"],
                }
                if ref := message.additional_kwargs.get("evidence_ref"):
                    turns[-1]["citation"]["evidence_ref"] = ref
    return turns


@app.before_request
def local_request():
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and origin != request.host_url.rstrip("/"):
            abort(403)
        if request.endpoint == "docx.save_file":
            if request.headers.get("X-Archive-Editor") != "docx" or request.mimetype != "multipart/form-data":
                abort(415)
        elif not request.is_json:
            abort(415)
    resume_history()


@app.errorhandler(Exception)
def error(exc):
    if isinstance(exc, EmbeddingUnavailable):
        return jsonify(code="embeddings_unavailable", error=str(exc)), 503
    if isinstance(exc, HistoryError):
        return jsonify(code=exc.code, message=exc.message, **exc.details), exc.status
    if isinstance(exc, IncompleteCatalogSelection):
        return jsonify(error=str(exc)), 409
    if isinstance(exc, InvalidCatalogDate):
        return jsonify(error=str(exc)), 400
    if isinstance(exc, HTTPException):
        return jsonify(error=exc.description), exc.code
    app.logger.exception("Archive operation failed")
    if type(exc).__name__ == "APIConnectionError":
        return jsonify(error="Cannot reach the local MLX server. Start it and try again."), 503
    return jsonify(error=str(exc)), 500


@app.get("/")
def home():
    session.setdefault("id", secrets.token_urlsafe(24))
    return render_template("archive.html", settings=config, profile_name=profile_name)


@app.get("/history/citations/<citation_id>")
def citation_permalink(citation_id):
    status = 200
    try:
        citation = read_citation(Store(db().db.uri), citation_id, window={"limit": 0})
    except HistoryError as exc:
        if exc.status != 404:
            raise
        citation, status = None, 404
    session.setdefault("id", secrets.token_urlsafe(24))
    return render_template("archive.html", settings=config, profile_name=profile_name, saved_citation=citation), status


@app.get("/api/library")
def list_documents():
    from archive_app.collection import collection_items

    files = []
    for item in collection_items(db(), library()):
        if not item["trashed"]:
            # Older clients expect the filesystem anchor in path-derived folder arrays.
            folders = (
                Path(item["path"]).parent.parts
                if item["kind"] == "source" and item["version"] == 0
                else item["folder"]
            )
            files.append({**item, "folders": folders})
    return jsonify(files)


def matching_documents(filters):
    fields = {
        "filename",
        "path",
        "language",
        "created_from",
        "created_before",
        "modified_from",
        "modified_before",
    }
    if (
        not isinstance(filters, dict)
        or filters.keys() - fields
        or any(not isinstance(value, str) for value in filters.values())
    ):
        abort(400, "Invalid document filters.")

    try:
        return db().search_documents(**filters)
    except ValueError as exc:
        abort(400, str(exc))


@app.get("/api/documents")
def document_catalog():
    return jsonify(matching_documents(request.args.to_dict()))


@app.get("/api/document")
def document():
    path = request.args["path"]
    if "original" in request.args or (window := parameters()) is not None:
        index = db()
        key = index.indexed_path(path)
        tracked = Store(index.db.uri).document(key)
        if not tracked and not index.read_document(key):
            abort(404, "Document is no longer in the index.")
        path = key
        result = index.passage_window(key, **window) if "original" not in request.args else {}
    else:
        result = {"rows": document_rows(path)}
    if is_page_key(path):
        page = Store(db().db.uri).document(path)
        if "original" in request.args:
            if not page:
                abort(404, "Page is unavailable.")
            return redirect(
                url_for(
                    "history.original", d=page["id"], r=page["indexed_revision"] or page["head"]
                )
            )
        return jsonify(**result, original=bool(page))
    original = ROOT / path
    available = original.is_file() and original.suffix.lower() in FORMATS
    if "original" in request.args:
        if not available:
            abort(404, "The original file is unavailable.")
        return send_file(
            original,
            as_attachment=original.suffix.lower() != ".pdf",
            mimetype="application/pdf"
            if original.suffix.lower() == ".pdf"
            else "application/octet-stream",
        )
    return jsonify(**result, original=available)


@app.route("/api/conversation", methods=["GET", "POST"])
def conversation():
    sid = session.get("id")
    if not sid:
        abort(400, "Open the archive page first.")

    with model_lock:
        state = conversations.setdefault(sid, {})
        if request.method == "GET":
            return jsonify(transcript(state["chat"]) if "chat" in state else [])

        action = request.json.get("action")
        if action == "reset":
            state.pop("chat", None)
            return jsonify([])
        if action == "continue":
            if "search" not in state or state.get("search_id") != request.json.get("search_id"):
                abort(409, "Run this agent search again to continue it in chat.")
            state["chat"] = state.pop("search")
            return jsonify(transcript(state["chat"]))
        abort(400, "Unknown conversation action.")


@app.post("/api/search")
def search():
    data = request.get_json()
    query = data.get("query")
    mode = data.get("mode")
    if not isinstance(query, str) or not query.strip():
        abort(400, "Enter a query.")

    limit = data.get("max_documents", config.result_limit)
    threshold = data.get("min_similarity")
    verified = data.get("verified_quotes")
    if verified is not None and type(verified) is not bool:
        abort(400, "verified_quotes must be a boolean.")
    passage_mode = data.get("passage_mode")
    if passage_mode is not None and passage_mode not in ("best", "ranked", "neighbors", "merged"):
        abort(400, "Choose a supported passage selection.")
    if type(limit) is not int or not 1 <= limit <= config.web_result_cap:
        abort(400, f"Maximum documents must be a whole number from 1 to {config.web_result_cap}.")
    if threshold is not None and (type(threshold) not in (int, float) or not -1 <= threshold <= 1):
        abort(400, "Minimum cosine similarity must be between -1 and 1.")

    filters = data.get("filters", {})
    if not isinstance(filters, dict):
        abort(400, "Expected document filters.")
    restrictions = (
        {"source_paths": [row["path"] for row in matching_documents(filters)]} if filters else {}
    )

    direct_mode = "ranked" if data.get("include_excerpts") is True else "best"
    if mode == "fts":
        hits = keyword_search(
            [query], db(), document_limit=limit, passage_mode=direct_mode, **restrictions
        )
    elif mode == "vector":
        with model_lock:
            hits = vector_search(
                query,
                embedder(),
                db(),
                document_limit=limit,
                passage_mode=direct_mode,
                min_similarity=threshold,
                **restrictions,
            )
    elif mode in {"agent", "chat"}:
        from archive_app.agent_handler import AgentHandler

        sid = session.get("id")
        if not sid:
            abort(400, "Open the archive page first.")
        with model_lock:
            state = conversations.setdefault(sid, {})
            agent = state.get("chat") if mode == "chat" else None
            if agent is None:
                agent = AgentHandler(
                    model(),
                    embedder(),
                    db(),
                    limit=limit,
                    distinct_documents=True,
                    min_similarity=threshold,
                    passage_mode=passage_mode or config.chat_passage_mode,
                )
            elif passage_mode is not None:
                agent.passage_mode = passage_mode

            if "filters" in data:
                agent.source_paths = restrictions.get("source_paths")
            if verified is not None:
                agent.verified_quotes = verified

            if mode == "agent":
                agent.search(query)
                state["search"] = agent
                state["search_id"] = secrets.token_urlsafe(16)
            else:
                agent.chat(query)
                state["chat"] = agent

            turn = transcript(agent)[-1]
            if mode == "agent":
                turn["search_id"] = state["search_id"]
            return jsonify(turn)
    else:
        abort(400, "Unknown search mode.")

    return jsonify(
        hits=[
            {
                "path": h["path"],
                "chunk_id": h["chunk_id"],
                "passage": h["text"],
                "similarity": h.get("similarity"),
                "fts_score": h.get("_score"),
                **({"evidence_ref": h["evidence_ref"]} if h.get("evidence_ref") else {}),
                **(
                    {"filename": h.get("filename") or display_filename(h["path"])}
                    if mode == "vector" or is_page_key(h["path"])
                    else {}
                ),
            }
            for h in hits
        ]
    )


def _indexing(processor):
    return processor.indexing() if isinstance(processor, ManagedEmbedder) else nullcontext()


def import_documents(paths, destination=None, retry=None):
    try:
        processor = embedder()
        with _indexing(processor):
            _import_documents(paths, destination, retry, processor)
    except Exception as exc:
        with job_lock:
            job["error"] = str(exc)
    finally:
        with job_lock:
            job.update(running=False, current="")


def _import_documents(paths, destination, retry, processor):
    roots = [paths] if isinstance(paths, Path) else paths
    selections = retry.items() if retry else ((path, destination) for path in roots)
    files, skipped = import_entries(selections, FORMATS)
    with job_lock:
        job.update(
            total=len(files),
            skipped=skipped,
            _pending={file: folder for file, folder, _ in files},
        )
    if not files:
        raise ValueError("No supported documents to import.")

    for file, folder, scan_error in files:
        with job_lock:
            job["current"] = str(file)
        result = {"path": str(file)}
        try:
            if scan_error or not file.is_file():
                raise ValueError(scan_error or "Source is unavailable.")
            if folder is not None:
                validate_folder(folder)
            check_memory()
            index = db()
            result.update(import_file(file, index, processor, publish_lock=model_lock, admission=heavy_work))
            if result.get("index_status") in {"pending", "running"}:
                wake_history()
            if folder is not None:
                key = index.indexed_path(str(file))
                result.update(key=key, folder=place_import(index, key, folder))
            elif "id" in job:
                result["key"] = index.indexed_path(str(file))
        except Exception as exc:
            result["error"] = str(exc) or type(exc).__name__
            if isinstance(exc, EmbeddingUnavailable):
                raise EmbeddingUnavailable(f"Import paused at {file.name}. {result['error']}") from exc
            if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                raise MemoryError(
                    f"Import stopped at {file.name}. {result['error']} Free memory and retry."
                ) from exc
            logging.warning("Import failed for %s: %s", file, result["error"])
        finally:
            with job_lock:
                job["files"].append(result)
                if "error" not in result:
                    job["_pending"].pop(file)


@app.post("/api/import/pick")
def pick_import():
    data = request.get_json()
    if not isinstance(data, dict) or data.keys() != {"kind"}:
        abort(400, "Choose files or a folder.")
    paths = pick_paths(data["kind"])
    return jsonify(paths=paths, cancelled=not paths)


@app.route("/api/import", methods=["GET", "POST"])
def imports():
    with job_lock:
        if request.method == "POST":
            if job["running"]:
                abort(409, "An import is already running.")
            data = request.get_json()
            if not isinstance(data, dict):
                abort(400, "Supply a file or folder selection.")
            retry = None
            if data.keys() == {"retry"}:
                if not job.get("id") or data["retry"] != job["id"]:
                    abort(409, "This import was replaced. Review the latest import.")
                if not job.get("error") and not any(row.get("error") for row in job["files"]):
                    abort(400, "There are no failed files to retry.")
                retry = job.get("_pending")
                paths = source_paths(job["paths"])
                destination = job["destination"]
            elif data.keys() == {"path"}:
                value = data["path"]
                paths = source_paths([value.strip() if isinstance(value, str) else value])
                path = paths[0]
                if not (path.is_dir() or path.is_file() and path.suffix.lower() in FORMATS):
                    abort(400, "Choose an existing folder or a PDF, DOCX, Markdown or text file.")
                destination = None
            elif "paths" in data and data.keys() <= {"paths", "destination"}:
                paths = source_paths(data["paths"])
                destination = validate_folder(data.get("destination", []))
            else:
                abort(400, "Supply a file or folder selection.")
            job.clear()
            job.update(
                id=secrets.token_urlsafe(12),
                running=True,
                files=[],
                current="",
                total=0,
                paths=list(map(str, paths)),
                destination=destination,
            )
            Thread(target=import_documents, args=(paths, destination, retry), daemon=True).start()
        return jsonify({key: value for key, value in job.items() if key != "_pending"})


if __name__ == "__main__":
    app.config["MANAGED_EMBEDDINGS"] = True
    db()  # Check the selected library's vector space before starting the worker.
    print(f"Embedding model: {config.embedding_model} | worker limit: {config.embedding_memory_mib} MiB"
          f" | archive: {config.database_path}", flush=True)
    encoder = embedder()
    if isinstance(encoder, ManagedEmbedder):
        atexit.register(encoder.close)
        encoder.start()
    resume_history()
    app.run(host="127.0.0.1", port=config.web_port)
