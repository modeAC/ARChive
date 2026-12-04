# ARChive

[![ARChive. Find documents from a half-remembered detail. Open source.](docs/assets/archive-readme.png)](https://github.com/modeAC/ARChive)

ARChive is a local document archive for finding a file from a vague recollection, looking up an exact identifier, or asking a question about indexed passages. It runs on Apple Silicon with Flask, Docling, LanceDB, and an optional MLX chat server.

**Project status:** This is a first draft. You can import documents, search them, and open the passages cited in chat. Chat can carry a file selection through follow-up questions. The next goal is to speed up repeat imports.

## Run it on macOS

From the repository root, use Python 3.15, the version used for local development. The first conversion, embedding, or chat request can require model downloads.

```sh
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos.txt
python web_app.py
```

1. Open [the local archive](http://127.0.0.1:8765). In **Import**, enter the path to a PDF, DOCX, Markdown or text file, or a folder to scan recursively. Wait for the per-file import results.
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

Edit the documented fields of `RuntimeConfig` and restart the consuming process. Imports use a 256-token chunk budget with peer merging enabled. Re-import an existing file to apply these settings to its stored passages. The CLI and web app share the defaults. Set `ARCHIVE_DB` for a different LanceDB directory, `ARCHIVE_PORT` for the web port, or `MLX_BASE_URL` for the chat endpoint. The default database is `ex_lancedb/` in the repository root. Use a fresh index and re-embed when changing encoders. [Configuration](config.py)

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

## Milestones and roadmap

| Status | Milestone | What to expect |
|---|---|---|
| Implemented | Local ingest and reader | Four file formats, contextual embeddings, catalog metadata, indexed passages and original-file access |
| Implemented | Search and cited chat | Vector search, FTS fallback, explicit metadata filters, reusable conversations and chunk-level citation checks |
| Implemented | Metadata-aware agent | Catalog counts and file lists, scoped refinements, and passage lookup for explicitly referenced catalog results |
| Next | Faster imports | Profile conversion, embedding and writes, then avoid redundant processing on re-import |
| Planned | Stronger evidence and faster answers | Expand held-out household cases and measure which answer retries recover correct facts |
| Later | Summaries and portability | Evaluate import-time summaries and a second inference backend |

## Current limitations

- Language requests in a prompt can trigger query translation. Use the explicit catalog filter when results must be in one language. Language and filesystem creation time can be unknown.
- A verified citation locates a unique verbatim excerpt. A model can still choose an irrelevant excerpt or draw the wrong conclusion. The agent targets simple factual tasks. Complex-analysis rejection currently relies on prompting.
- Web conversations live in the server process and clear on restart. Model operations share a lock, so a large file import can delay a query. Re-import currently reprocesses the file. Automatic summaries and conversation compression are pending.
- The tested deployment is local Apple Silicon. The application can connect to a compatible chat endpoint, but this project has yet to validate the full stack on Windows or Linux.

## Development

Python files use Black and isort with the repository's 100-column configuration. With those tools installed, run these checks from the repository root.

```sh
python -m isort --check-only archive_app *.py
python -m black --check archive_app *.py
```
