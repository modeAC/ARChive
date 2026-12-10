import ctypes
import json
import os
import re
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from config import config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def canonical_source_path(path):
    resolved = Path(path).resolve()
    if sys.platform == "darwin":
        import fcntl

        # APFS may accept multiple Unicode spellings for an existing name. The picker
        # and a typed path need the spelling on disk, including parent directory names.
        # O_EVTONLY obtains a metadata descriptor without opening a FIFO/device for I/O.
        try:
            mode = resolved.stat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                return resolved
            fd = os.open(resolved, os.O_EVTONLY | os.O_NONBLOCK)
            try:
                name = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0]
                return Path(os.fsdecode(name))
            finally:
                os.close(fd)
        except OSError:
            # Missing, unreadable and offline sources retain their existing path identity.
            pass
    return resolved


def is_page_key(key):
    return isinstance(key, str) and key.startswith("archive-page://")


def display_filename(key):
    name = key.replace("\\", "/").rsplit("/", 1)[-1]
    return unquote(name) if is_page_key(key) else name


def chunk_metadata(value):
    try:
        metadata = json.loads(value or "{}")
    except ValueError:
        return {}
    return metadata if isinstance(metadata, dict) else {}


def language_code(tag):
    if isinstance(tag, str):
        code = tag.strip().lower().replace("_", "-").split("-")[0]
        if re.fullmatch("[a-z]{2,3}", code) and code not in {"und", "zxx"}:
            return code
    return None


def file_language(path):
    if path.suffix.lower() == ".docx":
        try:
            with ZipFile(path) as doc:
                core = ElementTree.fromstring(doc.read("docProps/core.xml"))
                return language_code(core.findtext("{http://purl.org/dc/elements/1.1/}language"))
        except (OSError, BadZipFile, KeyError, ElementTree.ParseError):
            return None

    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        from docling.utils.locks import pypdfium2_lock
        from pypdfium2.raw import FPDFCatalog_GetLanguage

        try:
            with pypdfium2_lock, pdfium.PdfDocument(path) as pdf:
                size = FPDFCatalog_GetLanguage(pdf, None, 0)
                if size > 2:
                    buf = (ctypes.c_ushort * ((size + 1) // 2))()
                    FPDFCatalog_GetLanguage(pdf, buf, size)
                    return language_code(
                        bytes(buf)[: size - 2].decode("utf-16-le", errors="replace")
                    )
        except (OSError, pdfium.PdfiumError):
            return None
    return None


def document_record(key, chunks, *, language=None):
    snapshot = None
    if chunks:
        snapshot = chunk_metadata(chunks[0]["metadata_json"]).get("_snapshot")
    created = modified = None
    path = None
    if isinstance(snapshot, dict):
        created, modified = snapshot.get("created"), snapshot.get("modified")
    elif not is_page_key(key):
        path = PROJECT_ROOT / key
        try:
            stat = path.stat()
            created, modified = getattr(stat, "st_birthtime", None), stat.st_mtime
        except OSError:
            path = None

    lang = language
    if lang is None:
        for chunk in chunks:
            tag = chunk_metadata(chunk["metadata_json"]).get("language")
            lang = language_code(tag)
            if lang:
                break
    if not lang and path is not None:
        lang = file_language(path)

    if not lang:
        from langdetect import DetectorFactory, LangDetectException, detect_langs

        sample = "\n".join(
            c["text"][: config.language_chars_per_chunk]
            for c in chunks[: config.language_sample_chunks]
        )
        if sum(c.isalpha() for c in sample) >= config.language_min_letters:
            DetectorFactory.seed = 0
            try:
                best = detect_langs(sample)[0]
                if best.prob >= config.language_min_probability:
                    lang = language_code(best.lang)
            except LangDetectException:
                pass

    return dict(
        path=key,
        filename=display_filename(key),
        language=lang,
        created_at=datetime.fromtimestamp(created, timezone.utc) if created is not None else None,
        modified_at=datetime.fromtimestamp(modified, timezone.utc)
        if modified is not None
        else None,
    )
