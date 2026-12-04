"""Synthetic, disconnected archive. Stable one-letter document IDs keep hand labels readable."""
from datetime import datetime

import pyarrow as pa

from archive_app.archive_db import DOCUMENT_SCHEMA, VectorHandler
from config import config


# File path, explicit language tag, creation instant, modification instant. Null means unknown.
ROWS = {
    "a": ("Spanish/Harbor  - Audit (2).PDF", "en", "2024-02-29T23:59:59.999999Z", "2024-03-02T00:00:00Z"),
    "b": ("es/Harbor - Audit(2).pdf", "es-MX", "2024-03-01T00:00:00Z", "2024-03-01T00:00:00Z"),
    "c": ("Spanish/Harbor-Audit(3).pdf", None, "2024-03-01T00:00:00.000001Z", "2024-03-01T23:59:59.999999Z"),
    "d": ("es/notes.pdf.txt", "en-US", "2024-03-01T23:59:59.999999Z", "2024-02-29T23:59:59.999999Z"),
    "e": ("Spanish-ish/Harbor tax.pdf", "es", "2024-03-02T00:00:00Z", None),
    "f": ("English/Tax Ledger.pdf", "de-DE", "2024-03-02T00:00:01Z", "2024-03-02T00:00:01Z"),
    "g": ("en/Tax Ledger.pdf", "fr", None, "2024-03-01T00:00:00.000001Z"),
    "h": ("de/Tax Ledger.pdf", "en", None, None),
    "i": ("French/O'Brien_100%.MD", "fr", None, None),
    "j": ("fr/OBrien_100X.md", "fr", None, None),
    "k": ("tax/deep/Budget receipt.docx", "de", None, None),
    "l": ("taxi/Budget receipt.pdf", "uk", None, None),
    "m": ("shelf/tax.pdf", "uk", None, None),
    "n": ("German/Report A-B.pdf", "pl", None, None),
    "o": ("de/Report A - B.pdf", "es", None, None),
    "p": ("Polish/ГРАФІК.docx", "uk", None, None),
    "q": ("pl/ГРАФІК.docx", "de", None, None),
    "r": ("misc/unknown.txt", None, None, None),
    "s": ("English/appendix.txt", None, None, None),
    "t": ("es/Bridge memo.pdf", "de", None, None),
    "u": ("Spanish/notes.md", "en", None, None),
    "v": ("en/guide.tar.gz", "fr", None, None),
    "w": (r"misc\plans\Windows.PDF", "de", None, None),
    "x": ("fr/Rue – Nord (1).pdf", "fr", None, None),
    "y": ("French/Rue–Nord(1).pdf", "en", None, None),
    "z": ("misc/Cap.md", "en", None, None),
}

def paths(ids):
    return sorted(ROWS[key][0] for key in ids)


def build_db(uri):
    db = VectorHandler(str(uri))
    vector = [1.0] + [0.0] * (config.embedding_dimensions - 1)
    chunks = [
        dict(path=path, chunk_id="c0", text="catalogprobe", embedding_text="catalogprobe",
             vector=vector, metadata={"language": language} if language else {})
        for path, language, _, _ in ROWS.values()
    ]
    db.write(chunks)
    # Preserve the production filename and primary-language derivation. Physical filesystem
    # birthtimes are platform-dependent, so set known UTC dates after indexing the chunks.
    records = {row["path"]: row for row in db.documents.search().limit(None).to_list()}
    for path, _, created, modified in ROWS.values():
        records[path].update(
            created_at=datetime.fromisoformat(created) if created else None,
            modified_at=datetime.fromisoformat(modified) if modified else None,
        )
    db.documents.merge_insert("path").when_matched_update_all().execute(
        pa.Table.from_pylist(list(records.values()), schema=DOCUMENT_SCHEMA)
    )
    assert db.chunks.count_rows() == db.documents.count_rows() == len(ROWS)
    return db
