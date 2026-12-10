"""Read saved Word text and project physical pages without starting the embedder."""

import json
import logging
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from contextvars import ContextVar
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Lock
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

import psutil
from defusedxml.ElementTree import iterparse
from defusedxml.common import DefusedXmlException

from archive_app.document_metadata import PROJECT_ROOT
from archive_app.history.docx import EXPANDED_LIMIT, LIMIT, WORD
from archive_app.memory_guard import MIB, check_memory, process_bytes

_TEXT_KEY = "word-text-v2"
PAGE_LAYOUT_KEY = "eigenpal-2.43.0-pages-v1"
_EXPORTER = PROJECT_ROOT / "frontend" / "docx-editor" / "export-pages.mjs"
_TEXT_LIMIT = 4 * MIB
_OUTPUT_LIMIT = 12 * MIB
_RENDER_LIMIT = 768 * MIB
_RENDER_SECONDS = 75
_STORIES = re.compile(r"word/(?:document|header\d+|footer\d+|endnotes|footnotes)\.xml")
_RENDER_LOCK = Lock()
_render_check = ContextVar("render_check", default=None)
_MATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_MATH_LABELS = {_MATH + tag: label for tag, label in {
    "f": "fraction", "sSup": "superscript", "sSub": "subscript", "sSubSup": "subscript and superscript",
    "rad": "root", "m": "matrix", "nary": "operator",
}.items()}


class ProjectionUnavailable(Exception):
    """The snapshot could not safely be represented by a projection."""


class ProjectionDeferred(MemoryError):
    """Rendering was paused to preserve memory for the workspace."""


def _cached(store, digest, kind):
    with store.connect() as conn:
        row = conn.execute(
            "SELECT data FROM docx_projections WHERE digest=? AND kind=?", (digest, kind)
        ).fetchone()
    return json.loads(row[0]) if row else None


def _remember(store, digest, kind, value):
    with store.connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO docx_projections(digest,kind,data) VALUES(?,?,?)",
            (digest, kind, json.dumps(value, ensure_ascii=False)),
        )
    return value


@contextmanager
def _staged_snapshot(store, revision, path):
    if revision["size"] > LIMIT:
        raise ProjectionUnavailable("This saved Word file exceeds the 32 MiB comparison limit.")
    if path is not None:
        yield path
        return
    with TemporaryDirectory(prefix="archive-word-") as folder:
        snapshot = Path(folder) / "snapshot.docx"
        with snapshot.open("wb") as output:
            for block in store.stream_original(revision["document_id"], revision["id"]):
                output.write(block)
        yield snapshot


def _story_lines(source, features):
    stack, paragraphs = [], []
    hidden = 0
    excluded = {WORD + "del", WORD + "moveFrom"}
    for event, node in iterparse(source, events=("start", "end")):
        tag = node.tag
        if event == "start":
            stack.append(node)
            if tag in excluded:
                hidden += 1
            if tag == WORD + "p":
                paragraphs.append([])
            if not hidden and tag == _MATH + "oMath":
                features.add("equations")
            if not hidden and paragraphs:
                if tag in _MATH_LABELS:
                    paragraphs[-1].append(f"[{_MATH_LABELS[tag]} ")
                elif tag == _MATH + "den":
                    paragraphs[-1].append(" / ")
            continue
        if not hidden and paragraphs:
            if tag in (WORD + "t", _MATH + "t") and node.text:
                paragraphs[-1].append(node.text)
            elif tag in _MATH_LABELS:
                paragraphs[-1].append("]")
            elif tag == WORD + "sym":
                font = node.get(WORD + "font", "")
                code = node.get(WORD + "char", "")
                paragraphs[-1].append(f"[{font or 'Word symbol'} {code}]")
            elif tag == WORD + "tab":
                paragraphs[-1].append("\t")
            elif tag in (WORD + "br", WORD + "cr") and node.get(WORD + "type") not in (
                "page",
                "column",
            ):
                paragraphs[-1].append("\n")
            elif tag == WORD + "noBreakHyphen":
                paragraphs[-1].append("\u2011")
        if tag == WORD + "p":
            text = "".join(paragraphs.pop())
            if text.strip():
                yield text + "\n"
        if tag in excluded:
            hidden -= 1
        stack.pop()
        if stack:
            stack[-1].remove(node)
        node.clear()


def _read_text(path):
    lines, size, features = [], 0, set()
    try:
        with ZipFile(path) as package:
            parts = [part for part in package.infolist() if _STORIES.fullmatch(part.filename)]
            if sum(part.file_size for part in parts) > EXPANDED_LIMIT or not any(
                part.filename == "word/document.xml" for part in parts
            ):
                raise ProjectionUnavailable(
                    "The saved Word text could not be read within its limits."
                )
            # Keep the body first and compare repeated stories once, not once per rendered page.
            for part in sorted(
                parts, key=lambda part: (part.filename != "word/document.xml", part.filename)
            ):
                with package.open(part) as source:
                    for line in _story_lines(source, features):
                        size += len(line.encode())
                        if size > _TEXT_LIMIT or len(lines) >= 30_000:
                            raise ProjectionUnavailable(
                                "This saved Word file has too much text to compare."
                            )
                        lines.append(line)
    except (BadZipFile, KeyError, OSError, ParseError, DefusedXmlException, RuntimeError) as exc:
        raise ProjectionUnavailable("The saved Word text could not be read.") from exc
    return {"text": "".join(lines), "features": sorted(features)}


def snapshot_projection(store, revision, path=None):
    digest = revision["digest"]
    existing = _cached(store, digest, _TEXT_KEY)
    if existing is not None:
        return existing
    with _staged_snapshot(store, revision, path) as snapshot:
        return _remember(store, digest, _TEXT_KEY, _read_text(snapshot))


def diff_hunks(before, after):
    # Strip identical edges before matching. Word templates often repeat the same line.
    prefix, suffix = 0, 0
    common = min(len(before), len(after))
    while prefix < common and before[prefix] == after[prefix]:
        prefix += 1
    while suffix < common - prefix and before[-suffix - 1] == after[-suffix - 1]:
        suffix += 1
    hunks = [{"type": "equal", "text": "".join(before[:prefix])}] if prefix else []
    before_end, after_end = len(before) - suffix, len(after) - suffix
    middle_before, middle_after = before[prefix:before_end], after[prefix:after_end]
    matcher = SequenceMatcher(None, middle_before, middle_after)
    for tag, i, j, k, end in matcher.get_opcodes():
        if tag == "equal":
            hunks.append({"type": "equal", "text": "".join(middle_before[i:j])})
        else:
            if i < j:
                hunks.append({"type": "removed", "text": "".join(middle_before[i:j])})
            if k < end:
                hunks.append({"type": "added", "text": "".join(middle_after[k:end])})
    if suffix:
        hunks.append({"type": "equal", "text": "".join(before[before_end:])})
    return hunks


def revision_diff(store, before, after, after_path=None):
    kind = f"{_TEXT_KEY}:diff:{before['digest']}"
    adjacent = after["parent"] == before["id"]
    if adjacent:
        existing = _cached(store, after["digest"], kind)
        if existing is not None:
            return existing
    previous = snapshot_projection(store, before)
    current = snapshot_projection(store, after, after_path)
    result = {"hunks": diff_hunks(previous["text"].splitlines(keepends=True),
                                  current["text"].splitlines(keepends=True))}
    if "equations" in previous["features"] or "equations" in current["features"]:
        result["warnings"] = ["Word equations are compared using simplified text notation."]
    return _remember(store, after["digest"], kind, result) if adjacent else result


@contextmanager
def render_admission(check):
    token = _render_check.set(check)
    try:
        yield
    finally:
        _render_check.reset(token)


def render_pages(path):
    node = os.environ.get("ARCHIVE_NODE_EXECUTABLE") or shutil.which("node")
    if not node or not shutil.which(node) or not (
        _EXPORTER.parent / "node_modules/@docx-editor.dev/docx-to-markdown"
    ).is_dir():
        raise ProjectionUnavailable(
            "Install the Word editor dependencies to use page-aware indexing."
        )
    with _RENDER_LOCK, TemporaryFile() as output, TemporaryFile() as errors:
        check = _render_check.get()
        if check is not None:
            check()
        try:
            _renderer_headroom(320 * MIB, 320 * MIB)
        except MemoryError as exc:
            raise ProjectionDeferred(str(exc)) from exc
        with subprocess.Popen(
            [node, "--max-old-space-size=384", str(_EXPORTER), str(path)],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=errors,
        ) as child:
            process = psutil.Process(child.pid)
            deadline = time.monotonic() + _RENDER_SECONDS
            try:
                while child.poll() is None:
                    if check is not None:
                        check()
                    if time.monotonic() >= deadline:
                        raise ProjectionUnavailable("Word page layout exceeded its time limit.")
                    if output.tell() > _OUTPUT_LIMIT:
                        raise ProjectionUnavailable(
                            "The rendered Word pages exceed the indexing limit."
                        )
                    used = process_bytes(process)
                    if used >= _RENDER_LIMIT:
                        raise ProjectionUnavailable("Word page layout exceeded its memory limit.")
                    _renderer_headroom(192 * MIB, 64 * MIB, used)
                    time.sleep(0.05)
            except psutil.NoSuchProcess:
                child.wait()
            except MemoryError as exc:
                child.kill()
                raise ProjectionDeferred(str(exc)) from exc
            except BaseException:
                child.kill()
                raise
            if child.returncode < 0:
                raise ProjectionDeferred("Word page layout paused before completing.")
            if child.returncode:
                errors.seek(0)
                logging.info(
                    "Word page layout stopped: %s", errors.read(1024).decode(errors="replace")
                )
                raise ProjectionUnavailable("Word page layout could not read this saved file.")
        output.seek(0)
        data = output.read(_OUTPUT_LIMIT + 1)
    if len(data) > _OUTPUT_LIMIT:
        raise ProjectionUnavailable("The rendered Word pages exceed the indexing limit.")
    try:
        result = json.loads(data)
        pages = result["pages"]
        # Bundled substitutes can lack some static font faces, in both the editor and export.
        warnings = set(result["warnings"]) - {"incomplete-font"}
        if (
            warnings
            or not pages
            or len(pages) > 2000
            or any(not isinstance(page, str) for page in pages)
        ):
            raise ProjectionUnavailable("Word page layout did not cover the entire saved document.")
    except (ValueError, TypeError, KeyError) as exc:
        raise ProjectionUnavailable("Word page layout returned an unreadable result.") from exc
    return pages


def _renderer_headroom(reserve, margin, renderer_bytes=0):
    try:
        check_memory(include_children=True, reserve_extra=reserve, limit_margin=margin)
    except (PermissionError, psutil.AccessDenied):
        # Process enumeration can be blocked in a desktop sandbox; the known renderer is measurable.
        check_memory(reserve_extra=reserve, limit_margin=margin + renderer_bytes)


def snapshot_pages(store, revision, path=None):
    digest = revision["digest"]
    existing = _cached(store, digest, PAGE_LAYOUT_KEY)
    if existing is not None:
        return existing
    with _staged_snapshot(store, revision, path) as snapshot:
        if "equations" in snapshot_projection(store, revision, snapshot)["features"]:
            raise ProjectionUnavailable("Word equations require the full document extractor.")
        return _remember(store, digest, PAGE_LAYOUT_KEY, render_pages(snapshot))
