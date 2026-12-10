"""Publish edited files and their immutable revisions across a filesystem/SQLite boundary."""

import hashlib
import io
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from archive_app.history.store import FILE_LOCK, HistoryError, _append, _receipt


def read_file(path, limit):
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise HistoryError(
            409, "file_changed", "The file moved or was replaced. Reload or use Save As."
        )
    try:
        with path.open("rb") as source:
            return source.read(limit + 1)
    except OSError as exc:
        raise HistoryError(422, "unreadable_file", "Could not read the file.") from exc


def destination(value, suffix):
    try:
        path = Path(value).expanduser()
    except RuntimeError as exc:
        raise HistoryError(
            400, "invalid_destination", "Choose an existing destination folder."
        ) from exc
    if not path.is_absolute() or path.suffix.lower() != suffix or not path.parent.is_dir():
        raise HistoryError(
            400, "invalid_destination", f"Choose an absolute {suffix} path in an existing folder."
        )
    return path.parent.resolve() / path.name


def new_document(key, title, kind, folder, tags, doc=None):
    return dict(doc=doc or str(uuid4()), key=key, title=title, kind=kind, folder=folder, tags=tags)


def _check_target(path, expected, limit):
    if expected is None:
        if os.path.lexists(path):
            raise HistoryError(
                409, "file_exists", "A file already has that name. Choose another path."
            )
        if path.parent.resolve() != path.parent:
            raise HistoryError(409, "file_changed", "The destination folder moved.")
    elif hashlib.sha256(read_file(path, limit)).hexdigest() != expected:
        raise HistoryError(
            409, "file_changed", "The file changed on disk. Reload it or use Save As."
        )


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _is_staged_file(path, info):
    try:
        current = path.lstat()
    except FileNotFoundError:
        return False
    return [current.st_dev, current.st_ino] == info["identity"]


def _published(row, info):
    path = Path(row["target"])
    # A matching inode can be modified in place after a crash. For create-only
    # writes only our staged inode can establish ownership of an occupied name.
    staged = _is_staged_file(path, info)
    if not staged and (row["expected"] is None or Path(row["stage"]).exists()):
        return False
    try:
        return read_file(path, info.get("limit", 1024**2)) == row["content"]
    except HistoryError:
        return False


def _copy_metadata(source, staged):
    if sys.platform != "darwin":
        shutil.copystat(source, staged.name)
        return
    # macOS fcopyfile(COPYFILE_METADATA) retains Finder tags, resource forks
    # and ACLs. shutil.copystat on macOS only transfers ordinary stat fields.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    with source.open("rb") as original:
        if libc.fcopyfile(original.fileno(), staged.fileno(), None, 0x7):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), source)


def _publish(store, conn, row):
    info = json.loads(row["details"])
    target, stage = Path(row["target"]), Path(row["stage"])
    expected, data = row["expected"], row["content"]
    limit = info.get("limit", 1024**2)  # Journals written by the Markdown-only release.
    digest = hashlib.sha256(data).hexdigest()
    # An interrupted commit may have already published this exact staged inode.
    published = _published(row, info)
    if not published:
        _check_target(target, expected, limit)
        if not _is_staged_file(stage, info) or read_file(stage, limit) != data:
            raise HistoryError(409, "staging_changed", "The staged file changed.")
    doc = info["doc"]
    if "key" in info:
        conn.execute(
            """INSERT INTO documents(id,kind,path,index_path,title,initial_folder,initial_tags,disk_path)
               VALUES(?,?,?,?,?,?,?,?)""",
            (
                doc,
                info["kind"],
                info["key"],
                info["key"],
                info["title"],
                json.dumps(info["folder"]),
                json.dumps(info["tags"]),
                store.disk_key(target),
            ),
        )
    else:
        conn.execute("UPDATE documents SET disk_path=? WHERE id=?", (store.disk_key(target), doc))
    result = _append(
        conn,
        doc,
        digest,
        info["processor"],
        info["origin"],
        stream=io.BytesIO(data),
        size=len(data),
        title=info["title"],
        restored_from=info.get("restored_from"),
        skip_unchanged_index=target.suffix.lower() == ".docx" and info["origin"] == "save",
        source_stat=target.stat() if published else stage.stat(),
    )
    if "key" in info:
        result.update(folder=info["folder"], tags=info["tags"])
    conn.execute(
        "INSERT INTO operations VALUES(?,?,?)", (row["id"], row["signature"], json.dumps(result))
    )
    conn.execute("DELETE FROM markdown_writes WHERE id=?", (row["id"],))
    if not published and expected != digest:
        _check_target(target, expected, limit)
        if expected is None:
            try:
                os.link(stage, target)
            except FileExistsError as exc:
                raise HistoryError(409, "file_exists", "Choose a new filename.") from exc
        else:
            os.replace(stage, target)
    _sync_directory(target.parent)
    return result


def recover(store):
    if not store.path.is_file():
        return
    with store.connect() as conn:
        pending = [row[0] for row in conn.execute("SELECT id FROM markdown_writes")]
    for operation_id in pending:
        _finish_operation(store, operation_id, recovering=True)


def _keep_recovery_copy(store, row):
    directory = store.path.parent / "recovered"
    directory.mkdir(mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix="draft-", suffix=Path(row["target"]).suffix, delete=False
    ) as out:
        out.write(row["content"])
        out.flush()
        os.fsync(out.fileno())
    _sync_directory(directory)
    logging.warning("The destination %s changed. Recovered draft at %s", row["target"], out.name)


def _finish_operation(store, operation_id, *, recovering=False):
    stage = None
    try:
        with store._write() as conn:
            row = conn.execute(
                "SELECT * FROM markdown_writes WHERE id=?", (operation_id,)
            ).fetchone()
            if not row:
                return
            stage = Path(row["stage"])
            result = store.with_disk_path(_publish(store, conn, row))
    except Exception as exc:
        # A completed rename followed by a database failure must keep its recovery record.
        # Before publication, a failed operation can be retried from the intact base.
        with store._write() as conn:
            row = conn.execute(
                "SELECT * FROM markdown_writes WHERE id=?", (operation_id,)
            ).fetchone()
            if row:
                if _published(row, json.loads(row["details"])):
                    raise
                if recovering:
                    if not isinstance(exc, HistoryError):
                        raise
                    _keep_recovery_copy(store, row)
                conn.execute("DELETE FROM markdown_writes WHERE id=?", (operation_id,))
        if stage:
            stage.unlink(missing_ok=True)
        if recovering:
            return
        raise
    stage.unlink(missing_ok=True)
    return result


def write(store, operation_id, payload, processor, prepare, *, limit=1024**2):
    """Prepare a recoverable write, then publish the revision and file under a writer lock."""
    with FILE_LOCK:
        stage = None
        try:
            recover(store)
            with store._write(create=True) as conn:
                signature, previous = _receipt(conn, operation_id, payload)
                if previous is not None:
                    return store.with_disk_path(previous)
                target, expected, data, info = prepare(conn)
                _check_target(target, expected, limit)
                if expected is not None and not os.access(target, os.W_OK):
                    raise PermissionError(13, "Permission denied", str(target))
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, prefix=".archive-edit-", delete=False
                ) as tmp:
                    stage = Path(tmp.name)
                    if expected is not None:
                        _copy_metadata(target, tmp)
                    tmp.write(data)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    st = os.fstat(tmp.fileno())
                info.update(limit=limit, identity=[st.st_dev, st.st_ino], processor=processor)
                _sync_directory(target.parent)
                conn.execute(
                    "INSERT INTO markdown_writes VALUES(?,?,?,?,?,?,?)",
                    (
                        operation_id,
                        signature,
                        str(target),
                        str(stage),
                        expected,
                        data,
                        json.dumps(info),
                    ),
                )
            # From this commit on, recovery owns the staged file.
            stage = None
            return _finish_operation(store, operation_id)
        except OSError as exc:
            raise HistoryError(
                422, "file_write_failed", f"Could not save the file. {exc.strerror}."
            ) from exc
        finally:
            if stage is not None:
                stage.unlink(missing_ok=True)
