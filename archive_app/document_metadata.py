import ctypes
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from config import config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
        from pypdfium2.raw import FPDFCatalog_GetLanguage

        try:
            with pdfium.PdfDocument(path) as pdf:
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


def document_record(key, chunks):
    path = PROJECT_ROOT / key
    try:
        stat = path.stat()
    except OSError:
        stat = None

    lang = None
    for chunk in chunks:
        tag = (json.loads(chunk["metadata_json"] or "{}") or {}).get("language")
        lang = language_code(tag)
        if lang:
            break
    if not lang and stat:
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
        filename=key.replace("\\", "/").rsplit("/", 1)[-1],
        language=lang,
        created_at=datetime.fromtimestamp(stat.st_birthtime, timezone.utc)
        if stat and hasattr(stat, "st_birthtime")
        else None,
        modified_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc) if stat else None,
    )
