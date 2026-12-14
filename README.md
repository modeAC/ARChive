# ARChive

[![ARChive. Find documents from a half-remembered detail. Open source.](assets/archive-readme.png)](https://github.com/modeAC/ARChive)

ARChive is a local document archive for finding a file from a vague recollection, looking up an exact identifier, or asking a question about indexed passages. It runs on Apple Silicon with Flask, Docling, LanceDB, and an optional MLX chat server.

Organize sources in Collection, edit Markdown and Word documents, compare revisions, and pin passages that remain readable after a source changes. Chat can carry a file selection through follow-up questions. Repeat imports skip unchanged files and reuse embeddings for passages that survive an edit.

<video controls src="https://github.com/modeAC/ARChive/raw/refs/heads/main/assets/archive-ui-demo.mp4"></video>

[Watch the 13-second ARChive demo (MP4)](assets/archive-ui-demo.mp4)

## Run it on macOS

From the repository root, use Python 3.15, the version used for local development. The first conversion, embedding, or chat request can require model downloads.

```sh
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos.txt
python -m archive_app.launch
```

1. Open [the local archive](http://127.0.0.1:8765). Open **Collection → Import files**, choose a destination, then pick files or a folder, or enter a local path. A folder import preserves the selected directory and its supported descendants. Review the per-file results and retry failures from Collection.
2. In **Search**, use **Vector** for a description or **Full text** for a distinctive term. Vector search gives filename words a 20% ranking weight. Include a folder and filename, such as `de/guide.pdf`, to prioritize that file. Results are grouped by file in retrieval order. The strongest excerpt is visible first; expand the group for more matches. Each excerpt shows its cosine similarity or full-text score and opens at its source chunk. In neighbor mode, unscored passages are labeled “Adjacent context.” The reader can also open the original PDF or download the other supported originals while the source file is available.
3. Use **Document filters** to narrow by filename, path, primary language or file dates. Submit just the filters to browse the catalog. **Maximum documents** limits distinct files. **Minimum vector similarity** is an inclusive cosine cutoff and applies only to vector matches.

For **Agent** and **Chat**, start the model server in a second terminal from the same environment.

```sh
source .venv/bin/activate
python -m mlx_lm server --model mlx-community/Qwen3-1.7B-4bit --host 127.0.0.1 --port 8080
```

Agent search and chat can count or list indexed documents by filename, folder, language, and creation or modification date. Try “List English filenames containing 'css'” or “Count files modified before 2026-01-12.” The local model selects the catalog tool for file metadata and the vector tool for document contents. Catalog lookups accept filename fragments, complete filenames, file extensions, folders, languages, and date ranges. Counts include all matches inside the active document filters. Lists show up to **Maximum documents**. Continue with “Of those, how many have 'guide' in their filename?” to refine the same selection.

After a file list, ask “What do those files say about installation?” to search every match, including files beyond the display limit. Further questions about that selection keep its scope. “Switch to Ukrainian instead” replaces the language while retaining the filename and original UI restrictions. “Start over” begins a search within the current UI filters.

Agent search starts a new lookup. **Continue in chat** carries the results into a conversation. For an ordinary query, merged chat scores up to twenty cosine candidates using filename overlap, reranks the best ten against the question, and sends up to five chunks to the answer step. Use the passage selector to try the best match alone, the top chunks per file, or a match with neighbors. **Exact quote lookup** displays the verified excerpt for factual lookups. A CLI example runs against the same database and model server with `python prototype.py`.

## Configuration and data

ARChive starts with multilingual E5-small. Select another embedding model at launch with `--embedding-model`. The first launch of a model downloads its pinned Hugging Face files. Each process warms one model when embeddings are enabled.

```sh
python -m archive_app.launch --embedding-model minilm-l12
python -m archive_app.launch --help
```

| Launch model | Encoder | Dimensions | Default worker limit |
|---|---|---:|---:|
| `minilm-l12` | Multilingual MiniLM-L12-v2, CPU INT8 | 384 | 1,216 MiB |
| `e5-small` (default) | Multilingual E5-small, CPU INT8 | 384 | 1,152 MiB |
| `e5-large` | Multilingual E5-large, CPU INT8 | 1,024 | 2,048 MiB |

MiniLM uses the publisher’s 128-token input window. ARChive budgets up to 126 tokens for passage text and headings, leaving room for the two special tokens. [MiniLM model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)

On a six-language test over 24 tutorials, the first five search results contained a reviewed supporting passage for 9 of 11 questions with E5-small, 5 with MiniLM and 11 with E5-large. E5-large ranked the answer first for eight questions. E5-small is a good starting point for a new CPU archive.

On first use, ARChive builds a compact vocabulary and file-backed weights from the pinned model files. The extra disk space is about 124 MiB for E5-small or MiniLM and 547 MiB for E5-large. The cache lives under `$HF_HOME/archive/<revision>` by default. Set `ARCHIVE_MODEL_CACHE` to change its root. You can remove this derived cache while ARChive is closed. ARChive verifies the files before use and rebuilds missing or damaged files. If it cannot build them, it uses the original model files, which can require more RAM. Existing indexes remain compatible.

After a batch that converted documents, the app restarts the embedding worker to release the conversion libraries. The next search can pause briefly while the model reloads. Unchanged imports skip this restart. Large documents, full PDF layout analysis and OCR can still require more memory. The browser and separate MLX chat server have their own memory use outside the backend limit.

Each model opens its own on-disk archive, such as `ex_lancedb.e5-small/`, with its own collection, revision history, and embedding toggle. Selecting a previously used profile reopens its saved index. To move from Qwen or BGE, import your original documents into the profile you choose. The old archive and its history stay on disk. Only the selected archive is opened. Use `--archive /path/to/library` or `ARCHIVE_DB` to set the common base name.

The worker's limit includes document conversion. The supervisor checks its process tree during startup, indexing, search and idle time. Exceeding the sampled limit stops that worker and reports the reason in the Embeddings control. The system reserve and whole-application watchdog apply independently. To override a worker budget, pass e.g. `--embedding-model e5-large --embedding-memory-mib 1792`. The same settings are available through `ARCHIVE_EMBEDDING_MODEL` and `ARCHIVE_EMBEDDING_MEMORY_MIB`.

Imports target 256 tokens with peer merging enabled, subject to the selected encoder’s input limit. Set `ARCHIVE_PORT` for the web port or `MLX_BASE_URL` for the chat endpoint. [Configuration](config.py)

### Indexing settings

| Environment variable | Default behavior | Override |
|---|---|---|
| `ARCHIVE_EMBEDDING_PRECISION` | Pinned INT8 weights on CPU | `auto`, `model`, and `int8` all use those weights |
| `ARCHIVE_EMBEDDING_BATCH_SIZE` | 1 passage per batch | Any positive integer |
| `ARCHIVE_PDF_MODE` | `auto` selects native extraction for simple text PDFs | `standard` always uses full layout analysis and OCR |
| `ARCHIVE_MEMORY_LIMIT_MIB` | The workload can use up to half of physical RAM | A positive limit in MiB |

Plain, single-column text PDFs use Docling's native extractor when the extracted text agrees with the PDF text layer on every page. Scans, mixed pages, graphics, forms, and ambiguous layouts use the full converter with layout analysis and OCR. Set `ARCHIVE_PDF_MODE=standard` to use full conversion for every PDF, including plain-text documents where heading structure matters.

Re-import an older file once to record its content hash and processor settings. Subsequent imports skip unchanged files. After an edit, ARChive rebuilds the passage list and reuses embeddings for identical contextualized text from that file. Changing the batch size or PDF policy triggers a rebuild on the next import. If the source changes during processing, ARChive stops before replacing the indexed passages.

The default processor enables reuse for a model pinned to a Hub commit. A custom processor can supply a stable `cache_key` and implement `process_document(path, cached_vectors=...)`, or set its key to `None` to process every import. Update the key when its extraction or encoding behavior changes. For custom Docling weights, set `conversion_revision` to an identifier for those artifacts and update it when replacing them.

Imports check memory before conversion, between embedding batches and before writing. They stop the folder job when available RAM falls below 25% of physical memory (up to 4 GiB), or the process reaches half the machine's RAM. Set `ARCHIVE_MEMORY_LIMIT_MIB` to override the process budget. After freeing memory, retry the same path to skip completed files.

The startup command above also runs an external watchdog. It samples the server and its children every 250 ms and stops their process group on pressure, including during a long native PDF conversion. After a watchdog stop, restart the server and retry the import. To guard a standalone command, prefix it with `python -m archive_app.memory_guard`. With a direct `python web_app.py` launch, import checks run at stage boundaries. A sudden allocation can exceed a sampled limit.

The catalog can also be used independently from the agent.

```python
from archive_app.archive_db import VectorHandler
from archive_app.retrieval import retrieve_passages

db = VectorHandler()
files = db.search_documents(language="de", modified_from="2025-01-01")
paths = [file["path"] for file in files]
hits = db.search("Rechnungsnummer", chunk_limit=10, source_paths=paths)
passages = retrieve_passages(
    db, "Rechnungsnummer", document_limit=3, passage_mode="neighbors", source_paths=paths
)
```

The first lookup returns up to ten FTS hits, which can come from the same file. The second selects up to three files and reads the passages around each best hit. To rank by cosine similarity, pass a query embedding in place of the string. Merged chat reranks vector candidates and can issue a separate FTS lookup when evidence is insufficient.

## Version history and document editing

Open a source and select **Start history** to keep its current bytes and future revisions.
The reader lets you compare revisions, download a saved original, or pin a passage. From
Collection, **New Document** starts a Markdown draft in the selected folder. Save explicitly
to create a revision, and use **Pages** to return to authored documents. Moving, tagging or
trashing an item changes the archive listing while preserving its source file and citations.

Choose **Edit Markdown** on an imported UTF-8 `.md` file or **Edit DOCX** on a supported
Word document to capture its current contents and open a working copy. **Save** (Cmd/Ctrl+S) writes to the displayed path and records the
revision. **Save As…** lets you choose a new path, creates an independent file and switches
the editor to it. From History, **Restore in editor** opens the selected revision as an
unsaved draft. You can edit it, save it to the current file, use **Save As…** for a
separate file, or close the editor and choose **Discard draft**. Only Save advances the
original document’s history. If another app changes the file during editing, you can keep the draft with Save As
or reload the external changes. If an interrupted save conflicts with a later disk edit on
restart, ARChive keeps the draft under `<ARCHIVE_DB>.history/recovered/` and logs its path.
Markdown editing accepts files up to 1 MiB.

Authored pages keep their existing IDs and citation links. Their current files live under
`<ARCHIVE_DB>.history/pages/`, with the path shown in the editor. New pages get a file
on their first save. Older archive-only pages get one on their next save.
Include this directory and imported originals when backing up the current files.

### Word editor setup

Install Node.js 20.16+ on the 20.x line or Node.js 22.3+ (including npm). On a fresh checkout, install the Word editor’s locked Node packages and build its browser assets by running these commands from the repository root:

```sh
npm --prefix frontend/docx-editor ci
npm --prefix frontend/docx-editor run build
```

Keep Node.js on your path and the installed `frontend/docx-editor/node_modules` directory in place when starting Flask; ARChive uses them to render saved Word pages for indexing. **Collection → Edit DOCX** opens a full-window editor with a formatting toolbar and a Collection column. Collapse the column to the left rail to give the page more room. **Insert citation** creates an ordinary Word hyperlink to a pinned passage.

For repeated edits, open a Word document in the reader and choose **Edit in a new tab**.
Closing that editor releases the tab while keeping the Collection workspace open.
Opening an already indexed Word file captures its original. If the index has no verified
receipt, background indexing waits for a changed save or **Index this revision** in the
reader. Saved diffs are available while embeddings are off.

All three embedding profiles run on CPU using ONNX Runtime.

After saving, **View changes** compares the saved Word revisions even while indexing is pending. When ARChive has compatible rendered pages for both revisions, it rechunks the edited region and two pages on either side, reusing unchanged embeddings. Older revisions without compatible page data can require a full indexing pass. Page numbers follow the bundled editor's layout and fonts.

The **Embeddings** control shows loading and availability separately from the chat model. Embeddings warm up on startup when enabled. Turn them off to unload the model and pause updates that need vectors. Keyword search, saved revisions, and Word editing remain available. Enabling embeddings resumes pending revision work.

The editing limit is 32 MiB per file and 128 MiB expanded. A document with review markup, editing restrictions, embedded objects or a signature opens in the reader with its download action and a reason.

The local Flask API also supports these workflows. Import a file, then call
`POST /api/history/track` with its indexed path and a caller-generated `operation_id`.
Subsequent imports of that file capture changed bytes. Ordinary files stay searchable
without accumulating revisions. The first capture or page save creates the history database.

```sh
curl -sS http://127.0.0.1:8765/api/history/pages \
  -H 'Content-Type: application/json' \
  -d '{"title":"Filter maintenance","markdown":"Replace after 90 days.","operation_id":"create-maintenance-1"}'
```

The response includes the `document_id`, committed `head` revision and `index_status`.
Save another revision with `POST /api/history/documents/{id}/save`, providing the
current head as `base`, the Markdown and a fresh operation ID. Reuse the same operation
ID and request body when retrying a request. A stale base returns HTTP 409 and
`current_head`. Extraction and search indexing run in the background. A saved original
is available immediately at `/api/history/documents/{id}/revisions/{revision}/original`.

Search results for captured passages include `evidence_ref`. To save an exact quote,
POST that ref as `evidence_ref`, its zero-based Unicode `start` and exclusive `end`,
and an `operation_id` to `/api/history/citations`. Open the returned citation ID at
`/history/citations/{id}` to read the frozen quote after reimport or restart. Compare
source revisions at `/api/history/documents/{id}/compare?from={older}&to={newer}`.

Run one writing ARChive server per archive. History is stored beside the Lance directory
at `<ARCHIVE_DB>.history/history.sqlite3`. Folder membership, tags and Trash state use
`<ARCHIVE_DB>.collection.sqlite3`. Back up both databases with Python's SQLite backup API
or the SQLite shell's `.backup` command. Include the Lance directory in a stopped-app
backup to preserve the current search index as well. Each distinct source file version
retains its original bytes, so allow space for large PDF and DOCX revisions.

### Run the workspace checks

If you have the local test suite, run `python -m unittest discover -s tests -v` from the repository root. With the
Word editor built, the archive Python active, Playwright available to Node, and Chrome installed,
run `node tests/workspace_browser/run.cjs` for the desktop and mobile journeys. Set
`ARCHIVE_TEST_PYTHON` if the archive interpreter is outside the active environment.
The runner prints its temporary archive directory, starts the guarded loopback server,
and saves screenshots there. It uses deterministic embeddings and fixture picker
responses with real source files, SQLite, and LanceDB. Set `ARCHIVE_DOCX_CORPUS` to a
local directory to include additional Word round trips. The runner checks each export
in its temporary directory.

## Milestones and roadmap

| Status | Milestone | What to expect |
|---|---|---|
| Implemented | Local ingest and reader | Four file formats, contextual embeddings, catalog metadata, indexed passages and original-file access |
| Implemented | Search and cited chat | Vector search, FTS fallback, explicit metadata filters, reusable conversations and chunk-level citation checks |
| Implemented | Metadata-aware agent | Catalog counts and file lists, scoped refinements, and passage lookup for explicitly referenced catalog results |
| Implemented | Faster indexing | Native extraction for simple PDFs, configurable embedding batches, and passage reuse after edits |
| Implemented | Collection and history | Logical folders, tags, recoverable Trash, Markdown and DOCX editing, revision comparison and pinned citations |
| Planned | Stronger evidence and faster answers | Expand held-out household cases and measure which answer retries recover correct facts |
| Later | Summaries and portability | Evaluate import-time summaries and a second inference backend |

## Current limitations

- Language requests in a prompt can trigger query translation. Use the explicit catalog filter when results must be in one language. Language and filesystem creation time can be unknown.
- A verified citation locates a unique verbatim excerpt. A model can still choose an irrelevant excerpt or draw the wrong conclusion. The agent targets simple factual tasks. Complex-analysis rejection currently relies on prompting.
- Web conversations live in the server process and clear on restart. Document encoding shares the model lock with search and chat. The importer releases it between batches. Set `embedding_batch_size` to adjust how much document work runs in one batch. Automatic summaries and conversation compression are pending.
- The tested deployment is local Apple Silicon. The application can connect to a compatible chat endpoint, but this project has yet to validate the full stack on Windows or Linux.

## Development

Python files use Black and isort with the repository's 100-column configuration. With those tools installed, run these checks from the repository root.

```sh
python -m isort --check-only archive_app *.py
python -m black --check archive_app *.py
```
