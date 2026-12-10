"""Archive-local organization of indexed sources and authored documents."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from flask import Blueprint, jsonify, request

from archive_app.document_metadata import display_filename, is_page_key
from archive_app.history.store import HistoryError, Store, run_operation


def _labels(values, field, max_count):
    if not isinstance(values, list) or len(values) > max_count:
        raise HistoryError(400, "invalid_" + field, f"Supply up to {max_count} {field} entries.")
    for value in values:
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > 255
            or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in value)
        ):
            raise HistoryError(400, "invalid_" + field, f"Invalid {field} entry.")
    return values


def validate_folder(folder):
    parts = _labels(folder, "folder", 128)
    if any(part in (".", "..") or "/" in part or "\\" in part for part in parts):
        raise HistoryError(400, "invalid_folder", "Supply individual folder names.")
    return parts


def validate_tags(tags):
    return list(dict.fromkeys(tag.strip() for tag in _labels(tags, "tags", 64)))


def _source_id(path):
    return "source-" + hashlib.sha256(path.encode("utf-8", "surrogateescape")).hexdigest()


def _derived_folder(key):
    parent = Path(key).parent
    return list(parent.parts[1:] if parent.anchor else parent.parts)


class CollectionStore:
    def __init__(self, archive):
        archive = Path(archive).resolve()
        self.path = archive.with_name(archive.name + ".collection.sqlite3")

    @contextmanager
    def connection(self, write=False):
        if not write and not self.path.is_file():
            yield None
            return
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        uri = self.path.as_uri() + ("?mode=rwc" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as conn, conn:
            conn.row_factory = sqlite3.Row
            # Initialize while holding the write lock. Readers can encounter a new empty
            # database while the first writer is creating the tables.
            if write:
                conn.execute("BEGIN IMMEDIATE")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if not write:
                    yield None
                    return
                conn.execute(
                    """CREATE TABLE items(path TEXT PRIMARY KEY NOT NULL, folder TEXT NOT NULL,
                       tags TEXT NOT NULL, trashed INTEGER NOT NULL, version INTEGER NOT NULL)"""
                )
                conn.execute("CREATE TABLE folders(folder TEXT PRIMARY KEY NOT NULL)")
                conn.execute(
                    """CREATE TABLE operations(operation_id TEXT PRIMARY KEY NOT NULL,
                       signature TEXT NOT NULL, result TEXT NOT NULL)"""
                )
                conn.execute("PRAGMA user_version=1")
            elif version != 1:
                raise HistoryError(
                    503,
                    "unsupported_schema",
                    f"Upgrade ARChive to read collection schema version {version}.",
                )
            yield conn

    def metadata(self):
        with self.connection() as conn:
            return (
                {row["path"]: _metadata(row) for row in conn.execute("SELECT * FROM items")}
                if conn
                else {}
            )

    def hidden(self):
        with self.connection() as conn:
            return (
                [r[0] for r in conn.execute("SELECT path FROM items WHERE trashed=1")]
                if conn
                else []
            )

    def folders(self):
        with self.connection() as conn:
            return (
                [json.loads(r[0]) for r in conn.execute("SELECT folder FROM folders")]
                if conn
                else []
            )


def _metadata(row):
    return dict(
        folder=json.loads(row["folder"]),
        tags=json.loads(row["tags"]),
        trashed=bool(row["trashed"]),
        version=row["version"],
    )


def place_import(db, key, folder):
    """Remember the first explicit destination, including for previously untracked sources."""
    folder = validate_folder(folder)
    key = db.indexed_path(str(key))
    if doc := Store(db.db.uri).document(key):
        key = doc["index_path"]
    with CollectionStore(db.db.uri).connection(write=True) as conn:
        conn.execute(
            """INSERT INTO items(path,folder,tags,trashed,version) VALUES(?,?,'[]',0,1)
               ON CONFLICT(path) DO NOTHING""",
            (key, json.dumps(folder)),
        )
        return json.loads(
            conn.execute("SELECT folder FROM items WHERE path=?", (key,)).fetchone()[0]
        )


def _initial_item(key, count, doc=None):
    doc = doc or {}
    is_page = doc.get("kind") == "page" or is_page_key(key)
    title = doc.get("title") or display_filename(key)
    return dict(
        id=doc["id"] if is_page and "id" in doc else _source_id(key),
        path=key,
        filename=title + ".md" if is_page else display_filename(key),
        title=title,
        kind="page" if is_page else "source",
        count=count,
        folder=json.loads(doc["initial_folder"]) if doc.get("initial_folder")
        else (["Pages"] if is_page else _derived_folder(key)),
        tags=json.loads(doc.get("initial_tags", "[]")),
        trashed=False,
        version=0,
        document_id=doc.get("id"),
        head=doc.get("head"),
        ordinal=doc.get("ordinal"),
        index_status=doc.get("index_status"),
        indexed_revision=doc.get("indexed_revision"),
    )


def collection_items(db, counts):
    docs = {d["index_path"]: d for d in Store(db.db.uri).documents()}
    metadata = CollectionStore(db.db.uri).metadata()
    items = []
    for key in sorted(counts.keys() | docs.keys()):
        item = _initial_item(key, counts.get(key, 0), docs.get(key))
        item.update(metadata.get(key, {}))
        items.append(item)
    return items


def visible_pages(db):
    metadata = CollectionStore(db.db.uri).metadata()
    results = []
    for doc in Store(db.db.uri).pages():
        item = _initial_item(doc["index_path"], 0, doc)
        item.update(metadata.get(doc["index_path"], {}))
        if not item["trashed"]:
            results.append(
                {**doc, **{k: item[k] for k in ("folder", "tags", "trashed", "version")}}
            )
    return results


def _edit(conn, item, data):
    path = item["path"]
    row = conn.execute("SELECT * FROM items WHERE path=?", (path,)).fetchone()
    current = {**item, **(_metadata(row) if row else {})}
    if data["base"] != current["version"]:
        raise HistoryError(
            409,
            "stale_metadata",
            "This item was changed. Reload its details.",
            current_version=current["version"],
        )
    previous_folder = current["folder"]
    for field in ("folder", "tags", "trashed"):
        if field in data:
            current[field] = data[field]
    current["version"] += 1
    conn.execute(
        """INSERT INTO items(path,folder,tags,trashed,version) VALUES(?,?,?,?,?)
           ON CONFLICT(path) DO UPDATE SET folder=excluded.folder,tags=excluded.tags,
               trashed=excluded.trashed,version=excluded.version""",
        (
            path,
            json.dumps(current["folder"]),
            json.dumps(current["tags"]),
            current["trashed"],
            current["version"],
        ),
    )
    if "folder" in data:
        conn.execute("INSERT OR IGNORE INTO folders VALUES(?)", (json.dumps(previous_folder),))
    return current


def collection_blueprint(get_db, get_counts):
    bp = Blueprint("collection", __name__, url_prefix="/api/collection")

    @bp.get("")
    def listing():
        db = get_db()
        items = collection_items(db, get_counts())
        folders = {()}
        for folder in [*CollectionStore(db.db.uri).folders(), *(item["folder"] for item in items)]:
            folders.update(tuple(folder[:n]) for n in range(1, len(folder) + 1))
        return jsonify(items=items, folders=sorted(folders))

    @bp.get("/item")
    def one_item():
        db = get_db()
        path = request.args.get("path", "")
        if not path or "\x00" in path:
            raise HistoryError(400, "invalid_path", "Choose an indexed document.")
        key = db.indexed_path(path)
        doc = Store(db.db.uri).document(key)
        count = db.chunks.count_rows("path = '" + key.replace("'", "''") + "'")
        if not doc and not count:
            raise HistoryError(404, "not_found", "The document is no longer in the Collection.")
        item = _initial_item(key, count, doc)
        with db.collection.connection() as conn:
            row = conn.execute("SELECT * FROM items WHERE path=?", (key,)).fetchone() if conn else None
            if row:
                item.update(_metadata(row))
        return jsonify(item)

    @bp.post("/items/<item_id>")
    def change(item_id):
        data = request.get_json()
        if (
            not isinstance(data, dict)
            or not {"base", "operation_id"} < data.keys()
            or data.keys() - {"base", "operation_id", "folder", "tags", "trashed"}
            or type(data["base"]) is not int
            or data["base"] < 0
        ):
            raise HistoryError(
                400, "invalid_request", "Supply a base version and a metadata change."
            )
        if "trashed" in data and type(data["trashed"]) is not bool:
            raise HistoryError(400, "invalid_request", "Supply a Boolean trash state.")
        if "folder" in data:
            data["folder"] = validate_folder(data["folder"])
        if "tags" in data:
            data["tags"] = validate_tags(data["tags"])
        db = get_db()
        item = next((i for i in collection_items(db, get_counts()) if i["id"] == item_id), None)
        if not item:
            raise HistoryError(404, "item_not_found", "Collection item was not found.")
        with CollectionStore(db.db.uri).connection(write=True) as conn:
            result = run_operation(
                conn, data["operation_id"], ["edit", item_id, data], lambda: _edit(conn, item, data)
            )
        return jsonify(result)

    @bp.post("/folders")
    def create_folder():
        data = request.get_json()
        if not isinstance(data, dict) or data.keys() != {"folder", "operation_id"}:
            raise HistoryError(400, "invalid_request", "Supply a folder and an operation ID.")
        folder = validate_folder(data["folder"])
        with CollectionStore(get_db().db.uri).connection(write=True) as conn:

            def create():
                conn.execute("INSERT OR IGNORE INTO folders VALUES(?)", (json.dumps(folder),))
                return {"folder": folder}

            result = run_operation(conn, data["operation_id"], ["folder", folder], create)
        return jsonify(result), 201

    return bp
