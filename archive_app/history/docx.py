"""Bound and qualify Word packages before handing them to the browser or the writer."""
import posixpath
import zlib
from functools import lru_cache
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import unquote
from zipfile import BadZipFile, ZipFile

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from archive_app.history.store import HistoryError
from archive_app.memory_guard import check_memory

LIMIT = 32 * 1024**2
EXPANDED_LIMIT = 128 * 1024**2
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CONTENT_TYPES = "{http://schemas.openxmlformats.org/package/2006/content-types}"
REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
REVIEW_TAGS = {
    WORD + name
    for name in (
        "ins",
        "del",
        "moveFrom",
        "moveTo",
        "trackRevisions",
        "cellIns",
        "cellDel",
        "cellMerge",
        "tblGridChange",
        "numberingChange",
        "moveFromRangeStart",
        "moveFromRangeEnd",
        "moveToRangeStart",
        "moveToRangeEnd",
        "customXmlInsRangeStart",
        "customXmlInsRangeEnd",
        "customXmlDelRangeStart",
        "customXmlDelRangeEnd",
        "customXmlMoveFromRangeStart",
        "customXmlMoveFromRangeEnd",
        "customXmlMoveToRangeStart",
        "customXmlMoveToRangeEnd",
    )
}


def unsupported(feature):
    raise HistoryError(
        422, "docx_read_only", f"This document contains {feature}. Open it in Word to edit."
    )


def _relationships(part, body, names):
    base = posixpath.dirname(posixpath.dirname(part))
    for rel in ET.fromstring(body):
        kind = rel.get("Type", "")
        if "digital-signature" in kind:
            unsupported("a digital signature")
        if rel.get("TargetMode") == "External":
            if not kind.endswith("/hyperlink"):
                unsupported("externally linked content")
            continue
        raw = rel.get("Target", "").partition("#")[0]
        owner = posixpath.basename(part).removesuffix(".rels")
        member = posixpath.normpath(posixpath.join(base, raw or owner)).lstrip("/")
        if member not in names and unquote(member) not in names:
            raise ValueError("A referenced Word package part is missing")


def _inspect_word_part(name, body):
    xml = ET.fromstring(body)
    if name == "word/document.xml" and (
        xml.tag != WORD + "document" or xml.find(WORD + "body") is None
    ):
        raise ValueError("Missing document body")
    tags = {node.tag for node in xml.iter()}
    if tags & {WORD + "documentProtection", WORD + "writeProtection"}:
        unsupported("editing restrictions")
    if tags & REVIEW_TAGS or any(t.startswith(WORD) and t.endswith("PrChange") for t in tags):
        unsupported("tracked changes")
    if WORD + "altChunk" in tags:
        unsupported("embedded alternate-format content")

    if name == "word/document.xml" or name.startswith(
        ("word/header", "word/footer", "word/footnotes", "word/endnotes")
    ):
        if tags & {
            WORD + k for k in ("drawing", "pict", "object", "fldSimple", "instrText", "sym")
        }:
            return True
        return any((n.text or "").strip() for n in xml.iter() if n.tag.endswith("}t"))
    return False


def qualify(data):
    """Validate the editable package and report whether its stories contain content."""
    if len(data) > LIMIT:
        raise HistoryError(413, "file_too_large", "DOCX files must fit in 32 MiB.")
    try:
        with ZipFile(BytesIO(data)) as package:
            parts = package.infolist()
            expanded = sum(p.file_size for p in parts)
            if len(parts) > 4096 or expanded > EXPANDED_LIMIT:
                raise HistoryError(
                    413, "package_too_large", "The expanded Word package exceeds the editing limit."
                )
            if any(
                p.filename.lower().endswith((".xml", ".rels")) and p.file_size > 16 * 1024**2
                for p in parts
            ):
                raise HistoryError(
                    413, "package_too_large", "An XML part exceeds the 16 MiB editing limit."
                )
            if expanded > check_memory() // 4:
                raise HistoryError(
                    413, "memory_limit", "This package exceeds the available editing memory."
                )
            names = set(package.namelist())
            if len(names) != len(parts) or any(
                name.startswith("/") or "\\" in name or ".." in PurePosixPath(name).parts
                for name in names
            ):
                raise ValueError("Invalid package paths")
            if any(p.flag_bits & 1 for p in parts):
                unsupported("encryption")
            if any(n.lower().startswith("_xmlsignatures/") for n in names):
                unsupported("a digital signature")
            if any(
                n.lower().startswith(("word/activex/", "word/embeddings/"))
                or n.lower().endswith("vbaproject.bin")
                for n in names
            ):
                unsupported("macros or embedded objects")
            if "word/document.xml" not in names:
                raise ValueError("Missing Word content")
            types = ET.fromstring(package.read("[Content_Types].xml"))
            if not any(
                n.get("PartName") == "/word/document.xml" and n.get("ContentType") == MAIN
                for n in types.findall(CONTENT_TYPES + "Override")
            ):
                raise ValueError("Expected a Word document")
            root_rels = ET.fromstring(package.read("_rels/.rels"))
            if not any(
                r.get("Type", "").endswith("/officeDocument")
                and r.get("Target", "").lstrip("/") == "word/document.xml"
                and r.get("TargetMode") != "External"
                for r in root_rels.findall(REL + "Relationship")
            ):
                raise ValueError("Missing main relationship")
            has_content = False
            for part in parts:
                # Reading all members also verifies their CRC before accepting an upload.
                body = package.read(part)
                name = part.filename.lower()
                if name.startswith("word/comments"):
                    unsupported("review comments")
                if name.endswith(".rels"):
                    _relationships(part.filename, body, names)
                if name.startswith("word/") and name.endswith(".xml"):
                    has_content |= _inspect_word_part(name, body)
            return has_content
    except (
        BadZipFile,
        zlib.error,
        KeyError,
        ValueError,
        ET.ParseError,
        DefusedXmlException,
        RuntimeError,
        NotImplementedError,
        OSError,
    ) as exc:
        raise HistoryError(
            422, "invalid_docx", "The file is not a readable Word DOCX package."
        ) from exc


@lru_cache(maxsize=32)
def _edit_reason(path, fingerprint):
    # Cache the qualification result, never document bytes. Saves validate again.
    from archive_app.history.file_writes import read_file

    try:
        qualify(read_file(path, LIMIT))
    except HistoryError as exc:
        return exc.message
    return None


def capabilities(path, trashed):
    reason = "Restore this file from Trash to edit it." if trashed else None
    if not reason:
        try:
            st = path.stat()
            reason = _edit_reason(
                path, (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
            )
        except OSError:
            reason = "The Word file is unavailable on disk."
    return dict(
        can_edit_docx=reason is None, can_restore_to_disk=reason is None, edit_reason=reason
    )
