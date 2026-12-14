"""SQLite snapshots, immutable revision content and durable indexing jobs."""

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from urllib.parse import quote
from uuid import uuid4

from archive_app.memory_guard import check_memory

BLOCK = 1024 * 1024
SCHEMA_VERSION = 5
FILE_LOCK = RLock()
_INITIALIZE = Lock()


class HistoryError(Exception):
    def __init__(self, status, code, message, **details):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def _receipt(conn, operation_id, payload):
    if not isinstance(operation_id, str) or not operation_id.strip():
        raise HistoryError(400, "invalid_operation_id", "Provide a nonempty operation ID.")
    try:
        operation_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HistoryError(400, "invalid_operation_id", "Provide a UTF-8 operation ID.") from exc
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    row = conn.execute(
        "SELECT signature, result FROM operations WHERE operation_id=?", (operation_id,)
    ).fetchone()
    if row and row["signature"] != signature:
        raise HistoryError(
            409, "operation_conflict", "This operation ID was used for another request."
        )
    return signature, json.loads(row["result"]) if row else None


def run_operation(conn, operation_id, payload, action):
    """Replay or record a JSON result within the caller's write transaction."""
    signature, previous = _receipt(conn, operation_id, payload)
    if previous is not None:
        return previous
    result = action()
    conn.execute(
        "INSERT INTO operations(operation_id,signature,result) VALUES(?,?,?)",
        (operation_id, signature, json.dumps(result)),
    )
    return result


def _markdown_bytes(markdown):
    if not isinstance(markdown, str):
        raise HistoryError(400, "invalid_markdown", "Markdown must be a string.")
    try:
        data = markdown.replace("\r\n", "\n").replace("\r", "\n").encode()
    except UnicodeEncodeError as exc:
        raise HistoryError(
            400, "invalid_markdown", "Markdown must contain valid UTF-8 text."
        ) from exc
    if len(data) > 1024 * 1024:
        raise HistoryError(413, "markdown_too_large", "Markdown exceeds 1 MiB.")
    return data


def _page_title(title):
    if not isinstance(title, str) or not 1 <= len(title.strip()) <= 200:
        raise HistoryError(400, "invalid_title", "A page title must contain 1 to 200 characters.")
    try:
        title.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HistoryError(
            400, "invalid_title", "The title must contain valid UTF-8 text."
        ) from exc
    return title.strip()


def _version(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


DOCUMENT = """
    SELECT d.*, d.id AS document_id, r.ordinal, p.id AS indexed_extraction,
           p.revision_id AS indexed_revision, j.status AS index_status
    FROM documents d
    LEFT JOIN revisions r ON r.id=d.head
    LEFT JOIN jobs p ON p.id=d.indexed_job
    LEFT JOIN jobs j ON j.id=(SELECT max(id) FROM jobs WHERE revision_id=d.head)
"""


def _append(
    conn,
    doc,
    digest,
    processor,
    origin,
    *,
    stream=None,
    size=0,
    restored_from=None,
    source_stat=None,
    title=None,
    index_intent="rebuild",
    skip_unchanged_index=False,
):
    prior = conn.execute(
        "SELECT r.* FROM documents d JOIN revisions r ON d.head=r.id WHERE d.id=?", (doc,)
    ).fetchone()
    if title is None:
        title = conn.execute("SELECT title FROM documents WHERE id=?", (doc,)).fetchone()[0]
    unchanged = bool(
        prior and prior["digest"] == digest and prior["title"] == title and restored_from is None
    )
    if unchanged:
        head = prior["id"]
    else:
        if stream is not None:
            added = conn.execute(
                "INSERT INTO blobs(digest,size,data) VALUES(?,?,zeroblob(?)) "
                "ON CONFLICT(digest) DO NOTHING",
                (digest, size, size),
            )
            if added.rowcount and size:
                with conn.blobopen("blobs", "data", added.lastrowid) as blob:
                    while block := stream.read(BLOCK):
                        blob.write(block)
        head = str(uuid4())
        conn.execute(
            """INSERT INTO revisions(id,document_id,ordinal,parent,digest,title,created_at,origin,
                    restored_from,source_mtime,source_birthtime) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                head,
                doc,
                prior["ordinal"] + 1 if prior else 1,
                prior["id"] if prior else None,
                digest,
                title,
                datetime.now(timezone.utc).isoformat(),
                origin,
                restored_from,
                getattr(source_stat, "st_mtime", None),
                getattr(source_stat, "st_birthtime", None),
            ),
        )
        conn.execute("UPDATE documents SET head=?,title=? WHERE id=?", (head, title, doc))
    job = conn.execute(
        "SELECT id,processor,intent,status FROM jobs WHERE revision_id=? ORDER BY id DESC LIMIT 1",
        (head,),
    ).fetchone()
    promote = job and job["intent"] == "reuse_only" and index_intent == "rebuild" and origin == "import"
    if promote and job["status"] != "complete":
        conn.execute("UPDATE jobs SET intent='rebuild',status='pending',error=NULL WHERE id=?",
                     (job["id"],))
    elif not job or (
        index_intent == "rebuild" and (processor is None or job["processor"] != processor)
        and not (unchanged and skip_unchanged_index)
    ):
        conn.execute("INSERT INTO jobs(revision_id,processor,intent) VALUES(?,?,?)",
                     (head, processor, index_intent))
    result = dict(conn.execute(DOCUMENT + " WHERE d.id=?", (doc,)).fetchone())
    result["unchanged"] = unchanged
    return result


class Store:
    def __init__(self, archive_dir):
        archive = Path(archive_dir).resolve()
        self.archive_dir = archive
        self.path = archive.with_name(archive.name + ".history") / "history.sqlite3"

    @contextmanager
    def connect(self, create=False):
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise HistoryError(404, "history_not_found", "History has not been started.")
        uri = self.path.as_uri() + ("?mode=rwc" if create else "?mode=rw")
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version in (0, 1, 2, 3, 4):
                with _INITIALIZE:
                    # WAL permits simultaneous original downloads and capture/index writes.
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("BEGIN IMMEDIATE")
                    version = conn.execute("PRAGMA user_version").fetchone()[0]
                    if version == 0:
                        schema = Path(__file__).with_name("schema.sql").read_text()
                        for statement in schema.split(";"):
                            if statement.strip():
                                conn.execute(statement)
                    elif version == 1:
                        # Version 1 kept a single immutable title for the life of a document.
                        conn.execute("ALTER TABLE revisions ADD COLUMN title TEXT")
                        conn.execute(
                            "UPDATE revisions SET title=(SELECT title FROM documents "
                            "WHERE documents.id=revisions.document_id)"
                        )
                        conn.execute("ALTER TABLE documents ADD COLUMN initial_folder TEXT")
                        conn.execute(
                            "ALTER TABLE documents ADD COLUMN initial_tags TEXT NOT NULL DEFAULT '[]'"
                        )
                    if version < 3:
                        if "disk_path" not in {
                            r[1] for r in conn.execute("PRAGMA table_info(documents)")
                        }:
                            conn.execute("ALTER TABLE documents ADD COLUMN disk_path TEXT")
                        conn.execute(
                            "CREATE UNIQUE INDEX IF NOT EXISTS document_file ON documents(disk_path)"
                        )
                        conn.execute(
                            """CREATE TABLE IF NOT EXISTS markdown_writes(
                            id TEXT PRIMARY KEY, signature TEXT NOT NULL, target TEXT NOT NULL UNIQUE,
                            stage TEXT NOT NULL, expected TEXT, content BLOB NOT NULL, details TEXT NOT NULL)"""
                        )
                    if version < 4:
                        conn.execute(
                            """CREATE TABLE IF NOT EXISTS docx_projections (
                            digest TEXT NOT NULL REFERENCES blobs(digest),
                            kind TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (digest, kind))"""
                        )
                    if version < 5:
                        if "intent" not in {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}:
                            conn.execute("ALTER TABLE jobs ADD COLUMN intent TEXT NOT NULL DEFAULT 'rebuild'")
                        conn.execute("PRAGMA user_version=5")
                        version = 5
                    conn.commit()
            if version != SCHEMA_VERSION:
                raise HistoryError(
                    503,
                    "unsupported_schema",
                    f"Upgrade ARChive to read history schema version {version}.",
                )
            yield conn

    @contextmanager
    def _write(self, create=False):
        with FILE_LOCK, self.connect(create=create) as conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn

    def disk_key(self, path):
        path = Path(path)
        if path.is_relative_to(self.path.parent / "pages"):
            return str(path.relative_to(self.path.parent))
        return str(path)

    def with_disk_path(self, row):
        result = dict(row)
        if result.get("disk_path"):
            result["disk_path"] = str(self.path.parent / result["disk_path"])
        return result

    def document(self, path):
        if not self.path.is_file():
            return None
        key = str(path)
        with self.connect() as conn:
            row = conn.execute(
                DOCUMENT + " WHERE d.path=? OR d.index_path=?", (key, key)
            ).fetchone()
            if row is None and not key.startswith("archive-page://"):
                absolute = Path(key).resolve()
                row = conn.execute(
                    DOCUMENT + " WHERE d.path=? OR d.disk_path=?",
                    (str(absolute), self.disk_key(absolute)),
                ).fetchone()
            return self.with_disk_path(row) if row else None

    def documents(self, *, pages_only=False):
        if not self.path.is_file():
            return []
        with self.connect() as conn:
            return [
                self.with_disk_path(row)
                for row in conn.execute(
                    DOCUMENT
                    + (" WHERE d.kind='page'" if pages_only else "")
                    + " ORDER BY d.title COLLATE NOCASE, d.id"
                )
            ]

    def pages(self):
        return self.documents(pages_only=True)

    def revisions(self, doc):
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT r.*, (SELECT status FROM jobs WHERE revision_id=r.id
                    ORDER BY id DESC LIMIT 1) AS index_status FROM revisions r
                   WHERE document_id=? ORDER BY ordinal DESC""",
                (doc,),
            ).fetchall()
            if not rows:
                raise HistoryError(404, "document_not_found", "Document was not found.")
            return [dict(row) for row in rows]

    def revision(self, doc, rev):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT r.*, b.size FROM revisions r JOIN blobs b ON b.digest=r.digest "
                "WHERE r.document_id=? AND r.id=?",
                (doc, rev),
            ).fetchone()
            if not row:
                raise HistoryError(404, "revision_not_found", "Revision was not found.")
            return dict(row)

    def stream_original(self, doc, rev):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT b.rowid FROM blobs b JOIN revisions r ON r.digest=b.digest "
                "WHERE r.document_id=? AND r.id=?",
                (doc, rev),
            ).fetchone()
            if not row:
                raise HistoryError(404, "revision_not_found", "Revision was not found.")
            with conn.blobopen("blobs", "data", row[0], readonly=True) as blob:
                while block := blob.read(BLOCK):
                    yield block

    def editor_snapshot(self, doc, rev, limit):
        revision = self.revision(doc, rev)
        if revision["size"] > limit:
            raise HistoryError(413, "file_too_large", "This revision exceeds the editing limit.")
        return revision, b"".join(self.stream_original(doc, rev))

    def create_page(self, title, markdown, operation_id, processor, *, folder=None, tags=None):
        from archive_app.collection import validate_folder, validate_tags

        from archive_app.history import file_writes as files, markdown_files as md

        cleaned_title = _page_title(title)
        escaped = quote(cleaned_title, safe="")
        payload = ["create", title, markdown]
        # Retain the original receipt signature when an older client replays a request.
        if folder is not None or tags is not None:
            payload.append({"folder": folder, "tags": tags})
        destination = validate_folder(folder) if folder is not None else ["Pages"]
        labels = validate_tags(tags) if tags is not None else []
        data = _markdown_bytes(markdown)

        def prepare(conn):
            doc = str(uuid4())
            key = f"archive-page://{doc}/{escaped}.md"
            target = md.managed_path(self, doc, cleaned_title)
            target.parent.mkdir(parents=True, exist_ok=True)
            info = files.new_document(key, cleaned_title, "page", destination, labels, doc)
            return target, None, data, {**info, "origin": "create"}

        return files.write(self, operation_id, payload, processor, prepare)

    def save_as(
        self,
        path,
        markdown,
        operation_id,
        processor,
        *,
        folder=None,
        tags=None,
        document=None,
        revision=None,
    ):
        from archive_app.collection import validate_folder, validate_tags
        from archive_app.history import file_writes as files, markdown_files as md

        target = files.destination(path, ".md")
        data = _markdown_bytes(markdown)
        destination = validate_folder(folder if folder is not None else [])
        labels = validate_tags(tags if tags is not None else [])
        payload = ["save-as", str(target), markdown, destination, labels, document, revision]

        def prepare(conn):
            output = data
            if document is not None or revision is not None:
                original = conn.execute(
                    """SELECT b.data FROM revisions r JOIN blobs b ON b.digest=r.digest
                       JOIN documents d ON d.id=r.document_id WHERE d.id=? AND r.id=? AND b.size<=?
                       AND (d.kind='page' OR lower(substr(d.path,-3))='.md')""",
                    (document, revision, md.LIMIT),
                ).fetchone()
                if not original:
                    raise HistoryError(
                        422, "invalid_revision", "Choose a Markdown revision as the copy source."
                    )
                output = md.encoded_edit(original["data"], data)
            return self.prepare_copy(conn, target, output, destination, labels)

        return files.write(self, operation_id, payload, processor, prepare)

    def prepare_copy(self, conn, target, data, folder, tags):
        from archive_app.history import file_writes as files

        if conn.execute(
            "SELECT 1 FROM documents WHERE path=? OR disk_path=?",
            (str(target), self.disk_key(target)),
        ).fetchone():
            raise HistoryError(409, "file_exists", "This path already belongs to a document.")
        info = files.new_document(str(target), target.name, "source", folder, tags)
        return target, None, data, {**info, "origin": "create"}

    def _edit_file(
        self,
        doc,
        base,
        payload,
        operation_id,
        processor,
        *,
        markdown=None,
        title=None,
        restore=None,
        binary=None,
        file_format=".md",
    ):
        from archive_app.history import docx
        from archive_app.history import file_writes as files, markdown_files as md

        def prepare(conn):
            row = conn.execute("SELECT * FROM documents WHERE id=?", (doc,)).fetchone()
            if not row:
                raise HistoryError(404, "document_not_found", "Document was not found.")
            page = row["kind"] == "page"
            suffix = ".md" if page else Path(row["path"]).suffix.lower()
            if suffix not in (".md", ".docx") or (file_format and suffix != file_format):
                raise HistoryError(
                    422, "source_read_only", "Choose the matching editor for this file format."
                )
            if not page:
                from archive_app.collection import CollectionStore

                if row["index_path"] in CollectionStore(self.archive_dir).hidden():
                    raise HistoryError(
                        409, "trashed", "Restore this file from Trash before editing it."
                    )
            if row["head"] != base:
                raise HistoryError(
                    409, "stale_base", "A newer revision was saved.", current_head=row["head"]
                )
            materializing = page and row["disk_path"] is None
            if materializing:
                target = md.managed_path(self, doc, row["title"])
                target.parent.mkdir(parents=True, exist_ok=True)
            else:
                target = self.path.parent / (row["disk_path"] or row["path"])
            limit = docx.LIMIT if suffix == ".docx" else md.LIMIT
            revision = conn.execute(
                """SELECT r.title,r.digest,b.size,b.data FROM revisions r JOIN blobs b ON r.digest=b.digest
                   WHERE r.document_id=? AND r.id=? AND b.size<=?""",
                (doc, restore or base, limit),
            ).fetchone()
            if not revision:
                if not conn.execute(
                    "SELECT 1 FROM revisions WHERE document_id=? AND id=?", (doc, restore or base)
                ).fetchone():
                    raise HistoryError(404, "revision_not_found", "Revision was not found.")
                raise HistoryError(
                    413,
                    "file_too_large",
                    f"The revision exceeds the {limit // 1024**2} MiB editing limit.",
                )
            expected = (
                None
                if materializing
                else conn.execute("SELECT digest FROM revisions WHERE id=?", (base,)).fetchone()[0]
            )
            data = revision["data"]
            if suffix == ".docx":
                docx.qualify(data)
                if restore and base != restore:
                    _, current = self.editor_snapshot(doc, base, docx.LIMIT)
                    docx.qualify(current)
                if binary is not None:
                    data = binary
            if markdown is not None:
                data = md.encoded_edit(data, markdown)
            info = dict(
                doc=doc,
                title=(title or revision["title"]) if page else row["title"],
                origin="restore" if restore else "save",
                restored_from=restore,
            )
            return target, expected, data, info

        return files.write(
            self,
            operation_id,
            payload,
            processor,
            prepare,
            limit=docx.LIMIT if restore or binary is not None else md.LIMIT,
        )

    def save_page(
        self, doc, base, markdown, operation_id, processor, *, title=None, restored_from=None
    ):
        payload = ["save", doc, base, markdown]
        if title is not None:
            payload.append(title)
            title = _page_title(title)
        if restored_from is not None:
            payload.append({"restored_from": restored_from})
        data = None if markdown is None and title is not None else _markdown_bytes(markdown)
        return self._edit_file(
            doc,
            base,
            payload,
            operation_id,
            processor,
            title=title,
            markdown=data,
            restore=restored_from,
        )

    def save_docx(self, doc, base, data, payload, operation_id, processor, *, restored_from=None):
        return self._edit_file(
            doc,
            base,
            payload,
            operation_id,
            processor,
            binary=data,
            file_format=".docx",
            restore=restored_from,
        )

    def restore_page(self, doc, base, rev, operation_id, processor):
        return self._edit_file(
            doc,
            base,
            ["restore", doc, base, rev],
            operation_id,
            processor,
            restore=rev,
            file_format=None,
        )

    def _capture_unchanged(self, path, index_path, processor, index_intent):
        """Avoid staging another file when the current revision already owns its bytes."""
        check_memory()
        try:
            with path.open("rb") as source:
                initial = os.fstat(source.fileno())
                digest = hashlib.file_digest(source, "sha256").hexdigest()
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            return None  # Follow the usual capture and error handling path.
        with self._write() as conn:
            row = conn.execute(
                """SELECT d.id FROM documents d JOIN revisions r ON r.id=d.head
                   WHERE (d.path=? OR d.index_path=? OR d.disk_path=?)
                     AND r.digest=? AND r.title=d.title""",
                (str(path), str(index_path or path), self.disk_key(path), digest),
            ).fetchone()
            if not row:
                return None
            if not path.is_file() or _version(path.stat()) != _version(initial):
                raise HistoryError(409, "source_changed", "Source changed during capture. Retry the file.")
            return _append(conn, row["id"], digest, processor, "import",
                           source_stat=initial, index_intent=index_intent)

    def capture_source(
        self, path, processor, operation_id=None, *, index_path=None, qualify=None, limit=None,
        index_intent="rebuild"
    ):
        path = Path(path).resolve()
        payload = ["track", str(path)]
        if operation_id is not None and self.path.is_file():
            with self.connect() as conn:
                _, saved = _receipt(conn, operation_id, payload)
                if saved is not None:
                    return saved
        if operation_id is None and qualify is None and limit is None and self.path.is_file():
            unchanged = self._capture_unchanged(path, index_path, processor, index_intent)
            if unchanged:
                return unchanged
        with tempfile.TemporaryFile() as stage:
            digest = hashlib.sha256()
            try:
                with path.open("rb") as source:
                    initial = os.fstat(source.fileno())
                    block_size = min(BLOCK, check_memory())
                    while block := source.read(block_size):
                        if limit is not None and stage.tell() + len(block) > limit:
                            raise HistoryError(
                                413, "file_too_large", "File exceeds the editing limit."
                            )
                        digest.update(block)
                        stage.write(block)
            except (FileNotFoundError, IsADirectoryError, PermissionError) as exc:
                raise HistoryError(
                    422, "unreadable_source", "The source file cannot be read."
                ) from exc
            stage.seek(0)
            if qualify:
                qualify(stage)
                stage.seek(0)
            with self._write(create=True) as conn:

                def capture():
                    if not path.is_file() or _version(path.stat()) != _version(initial):
                        raise HistoryError(
                            409, "source_changed", "Source changed during capture. Retry the file."
                        )
                    row = conn.execute(
                        "SELECT id FROM documents WHERE path=? OR index_path=? OR disk_path=?",
                        (str(path), str(index_path or path), self.disk_key(path)),
                    ).fetchone()
                    doc = row["id"] if row else str(uuid4())
                    if not row:
                        conn.execute(
                            "INSERT INTO documents(id,kind,title,path,index_path) VALUES(?,'source',?,?,?)",
                            (doc, path.name, str(path), str(index_path or path)),
                        )
                    return _append(
                        conn,
                        doc,
                        digest.hexdigest(),
                        processor,
                        "import",
                        stream=stage,
                        size=initial.st_size,
                        source_stat=initial,
                        index_intent=index_intent,
                    )

                if operation_id is None:
                    return capture()
                return run_operation(conn, operation_id, payload, capture)
