"""Disk-backed transfer of managed indexing rows between the worker and Flask."""

import json
import sqlite3
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

BATCH = 128


def _create_vectors(conn, table):
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {table} "
        "(id INTEGER PRIMARY KEY, input TEXT UNIQUE NOT NULL, vector BLOB NOT NULL)"
    )


class StagedRows:
    def __init__(self, path):
        self.path = str(path)
        self.cache_path = None

    def _vector_table(self, conn):
        if self.cache_path and Path(self.cache_path).resolve() != Path(self.path).resolve():
            conn.execute("ATTACH DATABASE ? AS shared", (str(self.cache_path),))
            return "shared.encoded"
        return "main.encoded"

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            yield conn

    def _reset_rows(self, conn):
        table = self._vector_table(conn)
        conn.execute("BEGIN")
        _create_vectors(conn, table)
        conn.execute("DROP TABLE IF EXISTS rows")
        conn.execute("CREATE TABLE rows (data TEXT NOT NULL, vector BLOB, encoded_id INTEGER)")
        return table

    def write(self, rows):
        # Materialize an independent snapshot when combining Word pages.
        self.cache_path = None
        with self.connect() as conn:
            self._reset_rows(conn)
            for row in rows:
                vector = np.asarray(row["vector"], dtype="<f4")
                conn.execute(
                    "INSERT INTO rows (data,vector) VALUES (?,?)",
                    (
                        json.dumps({key: value for key, value in row.items() if key != "vector"}),
                        vector.tobytes(),
                    ),
                )

    def __len__(self):
        with self.connect() as conn:
            return conn.execute("SELECT count(*) FROM rows").fetchone()[0]

    def __iter__(self):
        with self.connect() as conn:
            table = self._vector_table(conn)
            records = conn.execute(
                "SELECT r.data, v.input, coalesce(r.vector,v.vector) FROM rows r "
                f"LEFT JOIN {table} v ON v.id=r.encoded_id ORDER BY r.rowid"
            )
            for data, text, vector in records:
                row = json.loads(data)
                if text is not None:
                    row["embedding_text"] = text
                row["vector"] = np.frombuffer(vector, dtype="<f4")
                yield row


def prepare_stage(uri, key, fingerprint, cache_path):
    """Seed exact-input vectors once per operation from one pinned archive version."""
    with StagedRows(cache_path).connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS origin (uri TEXT, path TEXT, processor TEXT)")
        origin = (str(uri), key, fingerprint)
        prior = conn.execute("SELECT * FROM origin").fetchone()
        if prior is not None:
            if prior != origin:
                raise ValueError("The vector cache belongs to a different document or processor.")
            return
        _create_vectors(conn, "encoded")
        if fingerprint and not fingerprint.startswith("pending:"):
            import lancedb

            from archive_app.archive_db import _literal
            from archive_app.importer import _receipt
            from archive_app.memory_guard import check_memory

            table = lancedb.connect(uri).open_table("chunks")
            table.checkout(table.version)
            query = (
                table.search()
                .where(f"path = {_literal(key)}")
                .select(["embedding_text", "vector", "metadata_json"])
                .limit(None)
            )
            for batch in query.to_batches(batch_size=BATCH):
                check_memory()
                texts = batch.column("embedding_text").to_pylist()
                metadata = batch.column("metadata_json").to_pylist()
                conn.executemany(
                    "INSERT OR IGNORE INTO encoded (input,vector) VALUES (?,?)",
                    (
                        (text, np.asarray(vector.values.to_numpy(), dtype="<f4").tobytes())
                        for text, vector, meta in zip(
                            texts, batch.column("vector"), metadata, strict=True
                        )
                        if text is not None
                        and _receipt(meta).get("processor") == fingerprint
                        and vector.is_valid
                        and not vector.values.null_count
                    ),
                )
        conn.execute("INSERT INTO origin VALUES (?,?,?)", origin)


def process_staged(processor, path, stage, cache_path=None):
    """Encode distinct missing inputs and stream passage references to disk."""
    stage.cache_path = cache_path
    with stage.connect() as conn:
        table = stage._reset_rows(conn)
        pending = iter(processor.iter_chunks(path))
        while rows := list(islice(pending, BATCH)):
            # The cache's integer IDs suffice to publish already encoded inputs.
            by_text = {row["embedding_text"]: row for row in rows}
            marks = ",".join("?" for _ in by_text)
            ids = dict(
                conn.execute(
                    f"SELECT input,id FROM {table} WHERE input IN ({marks})", tuple(by_text)
                )
            )
            missing = [row for text, row in by_text.items() if text not in ids]
            if missing:
                processor._embed_rows(missing, {})
                for row in missing:
                    text = row["embedding_text"]
                    vector = np.asarray(row["vector"], dtype="<f4")
                    ids[text] = conn.execute(
                        f"INSERT INTO {table} (input,vector) VALUES (?,?)", (text, vector.tobytes())
                    ).lastrowid
            conn.executemany(
                "INSERT INTO rows (data,encoded_id) VALUES (?,?)",
                (
                    (
                        json.dumps(
                            {k: v for k, v in row.items() if k not in {"embedding_text", "vector"}}
                        ),
                        ids[row["embedding_text"]],
                    )
                    for row in rows
                ),
            )


@contextmanager
def staging():
    with TemporaryDirectory(prefix="archive-index-") as directory:
        yield StagedRows(Path(directory) / "rows.sqlite")
