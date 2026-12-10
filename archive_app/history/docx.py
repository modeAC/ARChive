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


def _xml_children(source):
    stack = []
    for event, node in ET.iterparse(source, events=("start", "end")):
        if event == "start":
            stack.append(node)
        else:
            stack.pop()
            if len(stack) == 1:
                yield node
            if stack:
                stack[-1].remove(node)
            node.clear()


def _relationships(part, source, names):
    base = posixpath.dirname(posixpath.dirname(part))
    for rel in _xml_children(source):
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


def _inspect_word_part(name, source):
    story = name == "word/document.xml" or name.startswith(
        ("word/header", "word/footer", "word/footnotes", "word/endnotes")
    )
    content_tags = {WORD + tag for tag in ("drawing", "pict", "object", "fldSimple", "instrText", "sym")}
    stack = []
    tags = set()
    has_body = valid_root = has_content = False
    for event, node in ET.iterparse(source, events=("start", "end")):
        if event == "start":
            if not stack:
                valid_root = node.tag == WORD + "document"
            if len(stack) == 1 and node.tag == WORD + "body":
                has_body = True
            tag = node.tag
            if tag in {WORD + "documentProtection", WORD + "writeProtection", WORD + "altChunk"}:
                tags.add(tag)
            if tag in REVIEW_TAGS or tag.startswith(WORD) and tag.endswith("PrChange"):
                tags.add("review")
            stack.append(node)
        else:
            if story and (node.tag in content_tags or node.tag.endswith("}t") and (node.text or "").strip()):
                has_content = True
            stack.pop()
            if stack:
                stack[-1].remove(node)
            node.clear()
    if name == "word/document.xml" and not (valid_root and has_body):
        raise ValueError("Missing document body")
    if tags & {WORD + "documentProtection", WORD + "writeProtection"}:
        unsupported("editing restrictions")
    if "review" in tags:
        unsupported("tracked changes")
    if WORD + "altChunk" in tags:
        unsupported("embedded alternate-format content")
    return has_content


def qualify(data):
    return qualify_stream(BytesIO(data))


def qualify_stream(source):
    """Validate a seekable DOCX package and report whether its stories contain content."""
    source.seek(0, 2)
    if source.tell() > LIMIT:
        raise HistoryError(413, "file_too_large", "DOCX files must fit in 32 MiB.")
    try:
        with ZipFile(source) as package:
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
            with package.open("[Content_Types].xml") as types:
                matches = (
                    node.tag == CONTENT_TYPES + "Override"
                    and node.get("PartName") == "/word/document.xml"
                    and node.get("ContentType") == MAIN
                    for node in _xml_children(types)
                )
                if not sum(matches):
                    raise ValueError("Expected a Word document")
            with package.open("_rels/.rels") as root_rels:
                matches = (
                    node.tag == REL + "Relationship"
                    and node.get("Type", "").endswith("/officeDocument")
                    and node.get("Target", "").lstrip("/") == "word/document.xml"
                    and node.get("TargetMode") != "External"
                    for node in _xml_children(root_rels)
                )
                if not sum(matches):
                    raise ValueError("Missing main relationship")
            has_content = False
            for part in parts:
                # Reading all members also verifies their CRC before accepting an upload.
                name = part.filename.lower()
                if name.startswith("word/comments"):
                    unsupported("review comments")
                with package.open(part) as member:
                    if name.endswith(".rels"):
                        _relationships(part.filename, member, names)
                    elif name.startswith("word/") and name.endswith(".xml"):
                        has_content |= _inspect_word_part(name, member)
                    else:
                        while member.read(1024 * 1024):
                            pass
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
    try:
        with path.open("rb") as source:
            qualify_stream(source)
    except HistoryError as exc:
        if exc.code == "memory_limit":
            raise
        return exc.message
    return None


def capabilities(path, trashed, *, lightweight=False):
    reason = "Restore this file from Trash to edit it." if trashed else None
    if not reason:
        try:
            st = path.stat()
            if lightweight:
                return dict(can_edit_docx=st.st_size <= LIMIT, can_restore_to_disk=st.st_size <= LIMIT,
                            edit_reason=None if st.st_size <= LIMIT else "DOCX files must fit in 32 MiB.")
            reason = _edit_reason(
                path, (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
            )
        except HistoryError as exc:
            reason = exc.message
        except OSError:
            reason = "The Word file is unavailable on disk."
    return dict(
        can_edit_docx=reason is None, can_restore_to_disk=reason is None, edit_reason=reason
    )
