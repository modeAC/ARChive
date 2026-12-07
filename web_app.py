import json
import logging
import secrets
from collections import Counter
from functools import cache
from http.client import HTTPException as HTTPClientError
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlsplit
from urllib.request import urlopen

from flask import Flask, abort, jsonify, render_template, request, send_file, session
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from werkzeug.exceptions import HTTPException

from archive_app.agent_handler import AgentHandler
from archive_app.archive_db import VectorHandler
from archive_app.catalog_search import IncompleteCatalogSelection, InvalidCatalogDate
from archive_app.document_llm import local_chat_model
from archive_app.embedding import Embedder
from archive_app.importer import import_file
from archive_app.memory_guard import check_memory
from archive_app.retrieval import keyword_search, vector_search
from config import config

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
    return Embedder(model_lock=model_lock)


@cache
def model():
    return local_chat_model()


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
        abort(404, "Document is no longer in the index.")
    return sorted(rows, key=lambda row: int(row["chunk_id"].removeprefix("c")))


def library():
    paths = db().chunks.search().select(["path"]).limit(None).to_arrow().column("path").to_pylist()
    counts = Counter(paths)
    return {p: n for p, n in counts.items() if db().indexed_path(p) == p}


def transcript(agent):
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
    return turns


@app.before_request
def local_request():
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            abort(403)
        if not request.is_json:
            abort(415)


@app.errorhandler(Exception)
def error(exc):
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
    return render_template("archive.html", settings=config)


@app.get("/api/library")
def list_documents():
    return jsonify([
        {"path": path, "count": count, "folders": Path(path).parent.parts}
        for path, count in sorted(library().items())
    ])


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
    rows = document_rows(path)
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
    return jsonify(rows=rows, original=available)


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
                **({"filename": h["filename"]} if mode == "vector" else {}),
            }
            for h in hits
        ]
    )


def import_documents(path):
    try:
        files = (
            [path]
            if path.is_file()
            else sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS)
        )
        if not files:
            raise ValueError("No supported documents in this folder.")
        with job_lock:
            job["total"] = len(files)

        for file in files:
            with job_lock:
                job["current"] = str(file)
            result = {"path": str(file)}
            try:
                check_memory()
                result.update(import_file(file, db(), embedder(), publish_lock=model_lock))
            except Exception as exc:
                result["error"] = str(exc) or type(exc).__name__
                if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                    raise MemoryError(
                        f"Import stopped at {file.name}. {result['error']} Free memory and retry."
                    ) from exc
                logging.exception("Import failed for %s", file)
            finally:
                with job_lock:
                    job["files"].append(result)
    except Exception as exc:
        with job_lock:
            job["error"] = str(exc)
    finally:
        with job_lock:
            job.update(running=False, current="")


@app.route("/api/import", methods=["GET", "POST"])
def imports():
    with job_lock:
        if request.method == "POST":
            if job["running"]:
                abort(409, "An import is already running.")
            raw = request.json.get("path")
            if not isinstance(raw, str) or not raw.strip():
                abort(400, "Enter a file or folder path.")
            path = Path(raw.strip()).expanduser().resolve()
            if not (path.is_dir() or path.is_file() and path.suffix.lower() in FORMATS):
                abort(400, "Choose an existing folder or a PDF, DOCX, Markdown or text file.")

            job.clear()
            job.update(running=True, files=[], current="", total=0)
            Thread(target=import_documents, args=(path,), daemon=True).start()
        return jsonify(job)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=config.web_port)
