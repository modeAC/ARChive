import json
from collections import Counter
from datetime import datetime, timezone
from itertools import batched
from pathlib import Path

import lancedb
import pyarrow as pa

from archive_app.collection import CollectionStore
from archive_app.document_metadata import (
    PROJECT_ROOT,
    canonical_source_path,
    chunk_metadata,
    document_record,
    is_page_key,
    language_code,
)
from archive_app.history.store import Store
from config import config, profile

CHUNK_COLUMNS = ("path", "chunk_id", "text", "embedding_text", "metadata_json")
DISTINCT_BATCH = 64

CHUNK_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("chunk_id", pa.string()),
        ("text", pa.string()),
        ("embedding_text", pa.string()),
        ("vector", pa.list_(pa.float32(), config.embedding_dimensions)),
        ("metadata_json", pa.string()),
    ]
)
ENCODER_METADATA = b"archive.embedding"
CHUNK_SCHEMA = CHUNK_SCHEMA.with_metadata({ENCODER_METADATA: profile.index_identity.encode()})

DOCUMENT_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("filename", pa.string()),
        ("language", pa.string()),
        ("created_at", pa.timestamp("us", tz="UTC")),
        ("modified_at", pa.timestamp("us", tz="UTC")),
    ]
)


def _literal(value):
    return "'" + value.replace("'", "''") + "'"


def _paths(table):
    for batch in table.search().select(["path"]).limit(None).to_batches(batch_size=512):
        yield from batch.column("path").to_pylist()


def _evidence_refs(rows):
    for row in rows:
        metadata = chunk_metadata(row.pop("metadata_json"))
        ref = metadata.get("evidence_ref")
        if isinstance(ref, str) and ref:
            row["evidence_ref"] = ref
            if "extraction_id" in metadata:
                row["extraction_id"] = metadata["extraction_id"]
    return rows


def _distinct_hits(table, ranked, limit, score, min_similarity):
    """Read bounded result pages, excluding files whose best passage is already known."""
    def qualifies(hit):
        return score == "_score" or min_similarity is None or 1 - hit[score] >= min_similarity

    winners = {}
    size = min(limit, DISTINCT_BATCH)
    while True:
        rows = ranked(size, winners).to_list()
        first_query = not winners
        eligible = [row for row in rows if qualifies(row)]
        previous_scores = {hit[score] for hit in winners.values()}
        tied = False
        for row in eligible:
            if row[score] in previous_scores:
                tied = True
            if row["path"] not in winners:
                winners[row["path"]] = row
                previous_scores.add(row[score])
        finished = len(winners) >= limit or len(eligible) < size
        # Lance can order equal scores differently when either the filter or the
        # top-k depth changes. Replay the original depths when a winner can tie.
        if first_query and size == limit and finished:
            break
        if tied or (len(eligible) == size and eligible[-1][score] in previous_scores):
            return _tied_distinct_hits(table, ranked, limit, score, qualifies)
        if finished:
            break
        size = DISTINCT_BATCH
    return list(winners.values())[:limit]


def _tied_distinct_hits(table, ranked, limit, score, qualifies):
    # Rank only keys and scores at the original depths. Text is loaded once per winner.
    depth = limit
    while True:
        winners = {}
        count = 0
        query = ranked(depth, columns=("path",)).with_row_id(True)
        # LanceDB 0.41 exposes the native batch reader only on the table for FTS.
        for batch in table._execute_query(query.to_query_object(), batch_size=DISTINCT_BATCH):
            for row in batch.to_pylist():
                if qualifies(row):
                    count += 1
                    winners.setdefault(row["path"], row)
                    if len(winners) == limit:
                        break
            if len(winners) == limit:
                break
        if len(winners) == limit or count < depth:
            break
        depth *= 2
    result = []
    for group in batched(winners.values(), DISTINCT_BATCH):
        ids = [row["_rowid"] for row in group]
        rows = table.take_row_ids(ids).select(list(CHUNK_COLUMNS)).to_list()
        by_path = {row["path"]: row for row in rows}
        result.extend({**by_path[row["path"]], score: row[score]} for row in group)
    return result


class VectorHandler:
    def __init__(self, uri: str = config.database_path):
        self.db = lancedb.connect(uri)
        self.collection = CollectionStore(self.db.uri)
        self.history = Store(self.db.uri)

        # Local LanceDB stores each table and its indexes in a single directory.
        root = Path(self.db.uri)
        legacy, current = root / "docs.lance", root / "chunks.lance"
        if legacy.is_dir():
            raise ValueError(f"Legacy archive {root} requires re-importing the original files "
                             "into a new profile archive.")

        if current.exists():
            self.chunks = self.db.open_table("chunks")
        else:
            self.chunks = self.db.create_table("chunks", schema=CHUNK_SCHEMA, exist_ok=True)
        schema = self.chunks.schema
        identity = (schema.metadata or {}).get(ENCODER_METADATA)
        if (identity != profile.index_identity.encode()
                or schema.field("vector").type != CHUNK_SCHEMA.field("vector").type):
            raise ValueError(f"Archive {root} is incompatible with {profile.model}. "
                             "Use the matching profile archive or re-import the original files into a new one.")
        self.documents = self.db.create_table("documents", schema=DOCUMENT_SCHEMA, exist_ok=True)

        indexed = set(_paths(self.chunks))
        self._stored_paths = {}
        self._aliases = {}
        self._verified_imports = {}
        # Prefer an existing absolute key when an older import also stored its relative alias.
        for path in sorted(
            indexed, key=lambda p: (not is_page_key(p) and not Path(p).is_absolute(), p)
        ):
            absolute = self._absolute_path(path)
            preferred = self._stored_paths.setdefault(absolute, path)
            if preferred != path:
                self._aliases[path] = preferred
        self._exclude_aliases = (
            "path NOT IN (" + ", ".join(map(_literal, sorted(self._aliases))) + ")"
            if self._aliases
            else None
        )

        catalog = set(_paths(self.documents))
        self._refresh_documents(indexed - catalog)

    @staticmethod
    def _absolute_path(path):
        return path if is_page_key(path) else canonical_source_path(PROJECT_ROOT / path)

    def indexed_path(self, path):
        return self._stored_paths.get(self._absolute_path(path), path)

    def path_counts(self):
        counts = Counter(_paths(self.chunks))
        return {path: n for path, n in counts.items() if self.indexed_path(path) == path}

    def duplicate_paths(self):
        return self._aliases.copy()

    def document_chunks(self, key, columns):
        return (
            self.chunks.search()
            .where(f"path = {_literal(key)}")
            .select(columns)
            .limit(None)
            .to_arrow()
        )

    def passage_window(self, key, *, limit, mode="anchor", anchor=None, generation=None):
        from bisect import insort

        from archive_app.history.passage_window import envelope
        from archive_app.history.store import HistoryError

        if not limit:
            return envelope([], False, False, None, "chunk_id")
        table = self.db.open_table("chunks")
        version = str(table.version)
        table.checkout(int(version))
        if generation is not None and generation != version:
            raise HistoryError(409, "stale_window", "The search index changed. Reload this passage.")
        try:
            pivot = int(anchor.removeprefix("c")) if anchor is not None else 0
        except ValueError:
            raise HistoryError(400, "invalid_window", "Expected a numeric passage ID.") from None
        where = f"path = {_literal(key)}"
        lower, upper = [], []
        for batch in table.search().where(where).select(["chunk_id"]).limit(None).to_batches(batch_size=512):
            for chunk_id in batch.column(0).to_pylist():
                row = (int(chunk_id.removeprefix("c")), chunk_id)
                if row[0] < pivot or row[0] == pivot and mode == "after":
                    insort(lower, row)
                    if len(lower) > limit + 1:
                        lower.pop(0)
                if row[0] > pivot or row[0] == pivot and mode != "after":
                    insort(upper, row)
                    if len(upper) > limit + 1:
                        upper.pop()
        if mode == "before":
            selected = lower[-limit:]
            previous, following = len(lower) > limit, bool(upper)
        elif mode == "after":
            selected = upper[:limit]
            previous, following = bool(lower), len(upper) > limit
        else:
            left = min(len(lower), max(limit // 2, limit - len(upper)))
            selected = lower[len(lower) - left:] + upper[:limit - left]
            previous, following = len(lower) > left, len(upper) > limit - left
        ids = [chunk for _, chunk in selected]
        if not ids:
            return envelope([], False, False, version, "chunk_id")
        found = table.search().where(where + " AND chunk_id IN (" +
                                     ", ".join(map(_literal, ids)) + ")").select(
            ["chunk_id", "text"]
        ).limit(len(ids)).to_list()
        by_id = {row["chunk_id"]: row for row in found}
        return envelope([by_id[chunk] for chunk in ids], previous, following, version, "chunk_id")

    def inspect_import(self, key, digest, processor, *, source_version=None):
        """Check a receipt using metadata and fetch only the catalog sample."""
        from bisect import insort

        table = self.db.open_table("chunks")
        table.checkout(table.version)
        # A different connection can repair or remove rows. Use fresh table
        # generations, and cache only the tiny catalog record, never passages.
        signature = (table.version, self.db.open_table("documents").version,
                     source_version, digest, processor)
        known = self._verified_imports.get(key)
        if source_version and known and known[0] == signature:
            return known[1], known[2].copy()
        where = f"path = {_literal(key)}"
        count = table.count_rows(where)
        if not count:
            return 0, None
        receipt = {"count": count, "sha256": digest, "processor": processor}
        sample, lang = [], None
        query = table.search().where(where).select(["chunk_id", "metadata_json"]).limit(None)
        for batch in query.to_batches(batch_size=128):
            for row in batch.to_pylist():
                meta = chunk_metadata(row["metadata_json"])
                if meta.get("_import") != receipt:
                    return 0, None
                chunk = row["chunk_id"]
                rank = (len(chunk), chunk)
                insort(sample, rank)
                if len(sample) > config.language_sample_chunks:
                    sample.pop()
                candidate = language_code(meta.get("language"))
                if candidate and (lang is None or rank < lang[0]):
                    lang = rank, candidate
        ids = [chunk for _, chunk in sample]
        found = table.search().where(where + " AND chunk_id IN (" + ", ".join(map(_literal, ids)) + ")")
        found = found.select(["chunk_id", "text", "metadata_json"]).limit(len(ids)).to_list()
        by_id = {row["chunk_id"]: row for row in found}
        record = document_record(key, [by_id[chunk] for chunk in ids], language=lang[1] if lang else None)
        if source_version:
            if len(self._verified_imports) >= 128:
                self._verified_imports.clear()
            self._verified_imports[key] = signature, count, record.copy()
        return count, record

    def catalog_chunks(self, key):
        rows = self.document_chunks(key, ["chunk_id", "text", "metadata_json"]).to_pylist()
        return sorted(rows, key=lambda c: (len(c["chunk_id"]), c["chunk_id"]))

    def _store_documents(self, records):
        if records:
            (
                self.documents.merge_insert("path")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(pa.Table.from_pylist(records, schema=DOCUMENT_SCHEMA))
            )

    def _refresh_documents(self, paths):
        records = []
        for key in paths:
            chunks = self.catalog_chunks(key)
            if chunks:
                records.append(document_record(key, chunks))
        self._store_documents(records)

    def sync_document(self, key, chunks):
        # A touched source or an interrupted catalog write can leave metadata behind.
        record = document_record(key, chunks)
        self.sync_document_record(key, record)

    def sync_document_record(self, key, record):
        if record != self.read_document(key):
            self._store_documents([record])

    def read_document(self, path):
        key = self.indexed_path(path)
        rows = self.documents.search().where(f"path = {_literal(key)}").limit(1).to_list()
        return rows[0] if rows else None

    def _present_hits(self, rows):
        pages = {row["path"] for row in rows if is_page_key(row["path"])}
        if pages and self.history.path.is_file():
            names = {}
            with self.history.connect() as conn:
                for group in batched(pages, DISTINCT_BATCH):
                    marks = ", ".join("?" for _ in group)
                    names.update(conn.execute(
                        f"SELECT index_path, title || '.md' FROM documents "
                        f"WHERE kind='page' AND index_path IN ({marks})", group
                    ))
            for row in rows:
                if row["path"] in names:
                    row["filename"] = names[row["path"]]
        return _evidence_refs(rows)

    def search_documents(
        self,
        *,
        filename=None,
        path=None,
        language=None,
        created_from=None,
        created_before=None,
        modified_from=None,
        modified_before=None,
    ):
        """Combine literal substring filters, primary language, and half-open UTC time ranges."""
        metadata = {self.indexed_path(k): v for k, v in self.collection.metadata().items()}
        pages = {p["index_path"]: p for p in self.history.pages()}
        filters = [self._exclude_aliases] if self._exclude_aliases else []
        hidden = [path for path, entry in metadata.items() if entry["trashed"]]
        if hidden:
            filters.append("path NOT IN (" + ", ".join(map(_literal, hidden)) + ")")
        for field, value in (("filename", filename), ("path", path)):
            if value:
                clause = f"strpos(lower({field}), lower({_literal(value)})) > 0"
                if field == "filename":
                    renamed = [
                        p
                        for p, doc in pages.items()
                        if value.casefold() in (doc["title"] + ".md").casefold()
                    ]
                    if renamed:
                        clause = (
                            "("
                            + clause
                            + " OR path IN ("
                            + ", ".join(map(_literal, renamed))
                            + "))"
                        )
                filters.append(clause)
        if language:
            code = language_code(language)
            if not code:
                raise ValueError("Expected a language code such as 'uk' or 'en-US'")
            filters.append(f"language = {_literal(code)}")

        for field, op, value in (
            ("created_at", ">=", created_from),
            ("created_at", "<", created_before),
            ("modified_at", ">=", modified_from),
            ("modified_at", "<", modified_before),
        ):
            if value is not None:
                stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                stamp = stamp.astimezone(timezone.utc).isoformat()
                filters.append(f"{field} {op} TIMESTAMP '{stamp}'")

        query = self.documents.search()
        if filters:
            query = query.where(" AND ".join(filters))
        rows = []
        for row in query.limit(None).to_list():
            key = row["path"]
            if key in pages:
                row["filename"] = pages[key]["title"] + ".md"
                if filename and filename.casefold() not in row["filename"].casefold():
                    continue
                row["folder"] = json.loads(pages[key]["initial_folder"] or '["Pages"]')
            if key in metadata:
                row["folder"] = metadata[key]["folder"]
            rows.append(row)
        return sorted(rows, key=lambda r: r["path"])

    def write(self, chunks: list[dict], *, replace_path=None) -> None:
        if not chunks:
            if replace_path is not None:
                key = self.indexed_path(replace_path)
                self.chunks.delete(f"path = {_literal(key)}")
                self.sync_document(key, [])
            return

        rows = []
        keys = set()
        paths = {}
        stored = {}
        for path in dict.fromkeys(chunk["path"] for chunk in chunks):
            if not path:
                raise ValueError("Expected a nonempty document path")
            absolute = self._absolute_path(path)
            preferred = self._stored_paths.get(absolute)
            if preferred is None:
                # Files get canonical keys. Offline and synthetic records can supply a logical ID.
                preferred = str(absolute) if not is_page_key(path) and absolute.is_file() else path
            stored[path] = paths.setdefault(absolute, preferred)

        for chunk in chunks:
            key = (stored[chunk["path"]], chunk["chunk_id"])
            if not all(key) or key in keys:
                raise ValueError(
                    "Each chunk needs a nonempty, unique (path, chunk_id) in the batch"
                )
            keys.add(key)
            rows.append(
                {
                    "path": key[0],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "embedding_text": chunk["embedding_text"],
                    "vector": chunk["vector"],
                    "metadata_json": json.dumps(chunk.get("metadata", {}), ensure_ascii=False),
                }
            )

        merge = (
            self.chunks.merge_insert(["path", "chunk_id"])
            .when_matched_update_all()
            .when_not_matched_insert_all()
        )
        if replace_path is not None:
            replace_path = paths.get(self._absolute_path(replace_path), replace_path)
            if any(row["path"] != replace_path for row in rows):
                raise ValueError("Expected chunks from a single document")
            merge.when_not_matched_by_source_delete(f"path = {_literal(replace_path)}")
        merge.execute(pa.Table.from_pylist(rows, schema=CHUNK_SCHEMA))

        self._stored_paths.update(paths)
        self._refresh_documents({row["path"] for row in rows})

    def replace_document_batches(self, key, chunks):
        """Publish a complete document in one Lance transaction."""
        from itertools import islice

        from archive_app.index_staging import BATCH

        source = iter(chunks)
        sample = []
        language = None

        def batches():
            nonlocal language
            while block := list(islice(source, BATCH)):
                for row in block:
                    if row["path"] != key:
                        raise ValueError("Expected chunks from a single document.")
                    if len(sample) < config.language_sample_chunks:
                        sample.append({k: row[k] for k in ("text", "metadata_json")})
                    if language is None:
                        language = language_code(chunk_metadata(row["metadata_json"]).get("language"))
                yield pa.RecordBatch.from_pylist(block, schema=CHUNK_SCHEMA)

        stream = iter(batches())
        first = next(stream, None)
        if first is None:
            self.chunks.delete(f"path = {_literal(key)}")
        else:
            from tempfile import TemporaryFile

            # Lance consumes the Arrow stream in a different thread. Finish reading
            # the caller's SQLite cursor before handing the input to Lance.
            with TemporaryFile() as staged:
                with pa.ipc.new_stream(staged, CHUNK_SCHEMA) as writer:
                    writer.write_batch(first)
                    for batch in stream:
                        writer.write_batch(batch)
                staged.seek(0)
                with pa.ipc.open_stream(staged) as reader:
                    (self.chunks.merge_insert(["path", "chunk_id"])
                     .when_matched_update_all().when_not_matched_insert_all()
                     .when_not_matched_by_source_delete(f"path = {_literal(key)}").execute(reader))
            self._stored_paths[self._absolute_path(key)] = key
        self._store_documents([document_record(key, sample, language=language)])

    def _ensure_fts_index(self):
        from lancedb.index import FTS

        if not any(
            i.columns == ["embedding_text"] and i.index_type == "FTS"
            for i in self.chunks.list_indices()
        ):
            self.chunks.create_index(
                "embedding_text", config=FTS(stem=False, remove_stop_words=False), replace=False
            )

    def search_distinct(self, query, document_limit, **filters):
        return self.search(query, document_limit, distinct_documents=True, **filters)

    def search(
        self,
        query,
        chunk_limit: int = config.result_limit,
        *,
        min_similarity=None,
        source_path=None,
        source_paths=None,
        distinct_documents=False,
    ) -> list[dict]:
        if chunk_limit < 1:
            return []

        hidden = {self.indexed_path(p) for p in self.collection.hidden()}
        path_filter = self._exclude_aliases
        if source_paths is not None:
            source_paths = {self.indexed_path(p) for p in source_paths} - hidden
        if source_path:
            source_path = self.indexed_path(source_path)
            if source_path in hidden or (
                source_paths is not None and source_path not in source_paths
            ):
                return []
            path_filter = f"path = {_literal(source_path)}"
        elif source_paths is not None:
            allowed = sorted(set(source_paths))
            if not allowed:
                return []
            path_filter = "path IN (" + ", ".join(map(_literal, allowed)) + ")"
        elif hidden:
            visible = "path NOT IN (" + ", ".join(map(_literal, sorted(hidden))) + ")"
            path_filter = f"{path_filter} AND {visible}" if path_filter else visible

        is_text = isinstance(query, str)
        if is_text:
            from lancedb.query import MatchQuery

            if not query.strip() or self.chunks.count_rows() == 0:
                return []
            self._ensure_fts_index()

        table = self.chunks
        if distinct_documents:
            # Follow-up rankings and any tied winners must read the same publication.
            table = self.db.open_table("chunks")
            table.checkout(table.version)
        score = "_score" if is_text else "_distance"

        def ranked(limit, excluded=(), columns=CHUNK_COLUMNS):
            if is_text:
                result = table.search(MatchQuery(query, column="embedding_text"), query_type="fts")
            else:
                result = table.search(query).distance_type("cosine")
            clause = path_filter
            if excluded:
                extra = "path NOT IN (" + ", ".join(map(_literal, excluded)) + ")"
                clause = f"{clause} AND {extra}" if clause else extra
            if clause:
                result = result.where(clause, prefilter=True)
            return result.select([*columns, score]).limit(limit)

        if distinct_documents:
            rows = _distinct_hits(table, ranked, chunk_limit, score, min_similarity)
        else:
            rows = ranked(chunk_limit).to_list()

        if not is_text:
            for row in rows:
                row["similarity"] = 1 - row["_distance"]
            if min_similarity is not None:
                rows = [row for row in rows if row["similarity"] >= min_similarity]
        return self._present_hits(rows)

    def read_chunks(self, path, chunk_ids):
        if not chunk_ids or self.indexed_path(path) in {
            self.indexed_path(p) for p in self.collection.hidden()
        }:
            return []
        ids = ", ".join(map(_literal, chunk_ids))
        rows = (
            self.chunks.search()
            .where(f"path = {_literal(path)} AND chunk_id IN ({ids})")
            .select(list(CHUNK_COLUMNS))
            .limit(len(chunk_ids))
            .to_list()
        )
        return sorted(
            self._present_hits(rows), key=lambda row: int(row["chunk_id"].removeprefix("c"))
        )
