import json
from datetime import datetime, timezone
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
from config import config

CHUNK_COLUMNS = ("path", "chunk_id", "text", "embedding_text", "metadata_json")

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


def _evidence_refs(rows):
    for row in rows:
        metadata = chunk_metadata(row.pop("metadata_json"))
        ref = metadata.get("evidence_ref")
        if isinstance(ref, str) and ref:
            row["evidence_ref"] = ref
            if "extraction_id" in metadata:
                row["extraction_id"] = metadata["extraction_id"]
    return rows


class VectorHandler:
    def __init__(self, uri: str = config.database_path):
        self.db = lancedb.connect(uri)
        self.collection = CollectionStore(self.db.uri)
        self.history = Store(self.db.uri)

        # Local LanceDB stores each table and its indexes in a single directory.
        root = Path(self.db.uri)
        legacy, current = root / "docs.lance", root / "chunks.lance"
        if legacy.is_dir():
            if current.exists():
                raise FileExistsError(f"Both {legacy} and {current} exist")
            try:
                legacy.rename(current)
            except FileNotFoundError:
                if not current.is_dir():
                    raise

        self.chunks = self.db.create_table("chunks", schema=CHUNK_SCHEMA, exist_ok=True)
        self.documents = self.db.create_table("documents", schema=DOCUMENT_SCHEMA, exist_ok=True)

        indexed = set(
            self.chunks.search().select(["path"]).limit(None).to_arrow()["path"].to_pylist()
        )
        self._stored_paths = {}
        self._aliases = {}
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

        catalog = set(
            self.documents.search().select(["path"]).limit(None).to_arrow()["path"].to_pylist()
        )
        self._refresh_documents(indexed - catalog)

    @staticmethod
    def _absolute_path(path):
        return path if is_page_key(path) else canonical_source_path(PROJECT_ROOT / path)

    def indexed_path(self, path):
        return self._stored_paths.get(self._absolute_path(path), path)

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
        if record != self.read_document(key):
            self._store_documents([record])

    def read_document(self, path):
        key = self.indexed_path(path)
        rows = self.documents.search().where(f"path = {_literal(key)}").limit(1).to_list()
        return rows[0] if rows else None

    def _present_hits(self, rows):
        if any(is_page_key(row["path"]) for row in rows):
            names = {p["index_path"]: p["title"] + ".md" for p in self.history.pages()}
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

    def _ensure_fts_index(self):
        from lancedb.index import FTS

        if not any(
            i.columns == ["embedding_text"] and i.index_type == "FTS"
            for i in self.chunks.list_indices()
        ):
            self.chunks.create_index(
                "embedding_text", config=FTS(stem=False, remove_stop_words=False), replace=False
            )

    def search(
        self,
        query,
        chunk_limit: int = config.result_limit,
        *,
        min_similarity=None,
        source_path=None,
        source_paths=None,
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
            ranked = self.chunks.search(
                MatchQuery(query, column="embedding_text"), query_type="fts"
            )
        else:
            ranked = self.chunks.search(query).distance_type("cosine")
        if path_filter:
            ranked = ranked.where(path_filter, prefilter=True)
        score = "_score" if is_text else "_distance"
        rows = ranked.select([*CHUNK_COLUMNS, score]).limit(chunk_limit).to_list()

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
