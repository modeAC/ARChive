"""Disk-backed transfer of managed indexing rows between the worker and Flask."""

import json
import sqlite3
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

BATCH = 128


class StagedRows:
    def __init__(self, path):
        self.path = str(path)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            yield conn

    def write(self, rows):
        with self.connect() as conn:
            conn.execute("DROP TABLE IF EXISTS rows")
            conn.execute("CREATE TABLE rows (data TEXT NOT NULL, vector BLOB NOT NULL)")
            for row in rows:
                vector = np.asarray(row["vector"], dtype="<f4")
                conn.execute("INSERT INTO rows VALUES (?,?)", (
                    json.dumps({key: value for key, value in row.items() if key != "vector"}),
                    vector.tobytes(),
                ))

    def __len__(self):
        with self.connect() as conn:
            return conn.execute("SELECT count(*) FROM rows").fetchone()[0]

    def __iter__(self):
        with self.connect() as conn:
            for data, vector in conn.execute("SELECT data,vector FROM rows ORDER BY rowid"):
                yield {**json.loads(data), "vector": np.frombuffer(vector, dtype="<f4")}


def process_staged(processor, path, stage, uri, key, fingerprint, cache_path=None):
    table = None
    if fingerprint:
        import lancedb

        from archive_app.archive_db import _literal
        from archive_app.importer import _receipt

        table = lancedb.connect(uri).open_table("chunks")
        table.checkout(table.version)

    def batches():
        pending = iter(processor.iter_chunks(path))
        with StagedRows(cache_path or stage.path + ".cache").connect() as cache:
            cache.execute("CREATE TABLE IF NOT EXISTS encoded (input TEXT PRIMARY KEY, vector BLOB NOT NULL)")
            while rows := list(islice(pending, BATCH)):
                vectors = {}
                texts = list(dict.fromkeys(row["embedding_text"] for row in rows))
                for text in texts:
                    existing = cache.execute("SELECT vector FROM encoded WHERE input=?", (text,)).fetchone()
                    if existing:
                        vectors[text] = np.frombuffer(existing[0], dtype="<f4")
                missing = [text for text in texts if text not in vectors]
                if table is not None and missing:
                    query = table.search().where(
                        f"path = {_literal(key)} AND embedding_text IN ({', '.join(map(_literal, missing))})"
                    )
                    query = query.select(["chunk_id", "embedding_text", "metadata_json"]).limit(None)
                    ids = {}
                    for batch in query.to_batches(batch_size=BATCH):
                        for prior in batch.to_pylist():
                            if _receipt(prior["metadata_json"]).get("processor") == fingerprint:
                                ids.setdefault(prior["embedding_text"], prior["chunk_id"])
                    if ids:
                        chosen = ", ".join(map(_literal, ids.values()))
                        vectors.update({
                            prior["embedding_text"]: prior["vector"]
                            for prior in table.search().where(
                                f"path = {_literal(key)} AND chunk_id IN ({chosen})"
                            ).select(["embedding_text", "vector"]).limit(len(ids)).to_list()
                        })
                processor._embed_rows(rows, vectors)
                cache.executemany("INSERT OR IGNORE INTO encoded VALUES (?,?)", (
                    (text, np.asarray(vector, dtype="<f4").tobytes())
                    for text, vector in vectors.items()
                ))
                cache.commit()
                yield from rows

    # Use separate files so input cache commits do not contend with the output writer.
    stage.write(batches())


@contextmanager
def staging():
    with TemporaryDirectory(prefix="archive-index-") as directory:
        yield StagedRows(Path(directory) / "rows.sqlite")
