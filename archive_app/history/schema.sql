CREATE TABLE blobs (
    digest TEXT PRIMARY KEY NOT NULL,
    size INTEGER NOT NULL CHECK (size >= 0),
    data BLOB NOT NULL
);
CREATE TABLE documents (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('page', 'source')),
    title TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    index_path TEXT NOT NULL UNIQUE,
    initial_folder TEXT,
    initial_tags TEXT NOT NULL DEFAULT '[]',
    head TEXT REFERENCES revisions(id),
    indexed_job INTEGER REFERENCES jobs(id)
);
CREATE TABLE revisions (
    id TEXT PRIMARY KEY NOT NULL,
    document_id TEXT NOT NULL REFERENCES documents(id),
    ordinal INTEGER NOT NULL,
    parent TEXT REFERENCES revisions(id),
    digest TEXT NOT NULL REFERENCES blobs(digest),
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    origin TEXT NOT NULL,
    restored_from TEXT REFERENCES revisions(id),
    default_job INTEGER REFERENCES jobs(id),
    source_mtime REAL,
    source_birthtime REAL,
    UNIQUE (document_id, ordinal)
);
CREATE TABLE jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    revision_id TEXT NOT NULL REFERENCES revisions(id),
    processor TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    frozen INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX jobs_revision ON jobs(revision_id, id);
CREATE INDEX jobs_work ON jobs(status, id);
CREATE TABLE passages (
    ref TEXT PRIMARY KEY NOT NULL,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    chunk_id TEXT NOT NULL,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    position INTEGER NOT NULL,
    embedding_text TEXT,
    vector BLOB,
    UNIQUE (job_id, position)
);
CREATE TABLE citations (
    id TEXT PRIMARY KEY NOT NULL,
    ref TEXT NOT NULL REFERENCES passages(ref),
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    quote TEXT NOT NULL,
    prefix TEXT NOT NULL,
    suffix TEXT NOT NULL
);
CREATE TABLE operations (
    operation_id TEXT PRIMARY KEY NOT NULL,
    signature TEXT NOT NULL,
    result TEXT NOT NULL
);
