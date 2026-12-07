"""Select model-free extraction for plain, single-column text PDFs."""

import hashlib
import unicodedata
from collections import defaultdict
from contextlib import closing
from functools import cached_property

import pypdfium2 as pdfium
from docling.utils.locks import pypdfium2_lock

from archive_app.memory_guard import check_memory


def _text_digest(text):
    # The parsers can differ in ligatures and whitespace between text runs.
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(normalized.encode()).digest()


def _single_column(boxes, page_width):
    margin = None
    for left, bottom, right, top in boxes:
        height = top - bottom
        if height <= 0 or right <= left:
            return False
        if margin is None:
            margin = left
        elif abs(bottom - previous_bottom) <= height / 3:
            # Adjacent runs may be separate words or fonts on the same line.
            if not -2 <= left - previous_right <= height:
                return False
        elif top > previous_bottom + height / 3 or abs(left - margin) > page_width * 0.05:
            return False
        previous_right, previous_bottom = right, bottom
    return margin is not None


def _simple_page_digest(page):
    raw = pdfium.raw
    if page.get_rotation() or raw.FPDFPage_GetAnnotCount(page):
        return None
    for obj in page.get_objects(max_depth=1):
        if obj.type != raw.FPDF_PAGEOBJ_TEXT:
            return None
        if raw.FPDFTextObj_GetTextRenderMode(obj) != raw.FPDF_TEXTRENDERMODE_FILL:
            return None
        matrix = obj.get_matrix()
        if matrix.b or matrix.c or matrix.a <= 0 or matrix.d <= 0:
            return None
    with closing(page.get_textpage()) as textpage:
        boxes = (textpage.get_rect(i) for i in range(textpage.count_rects()))
        if not _single_column(boxes, page.get_width()):
            return None
        text = textpage.get_text_bounded()
        if not any(c.isalnum() for c in text) or "\ufffd" in text or "   " in text or "\t" in text:
            return None
        return _text_digest(text)


def _simple_page_digests(path):
    digests = []
    try:
        with pypdfium2_lock, pdfium.PdfDocument(path) as pdf:
            for index in range(len(pdf)):
                check_memory()
                with closing(pdf[index]) as page:
                    digest = _simple_page_digest(page)
                if digest is None:
                    return []
                digests.append(digest)
    except pdfium.PdfiumError:
        return []
    return digests


class AutomaticPdfConverter:
    def __init__(self, standard):
        self.standard = standard

    @cached_property
    def native(self):
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, NativePdfFormatOption

        return DocumentConverter(format_options={InputFormat.PDF: NativePdfFormatOption()})

    def convert(self, path):
        expected = _simple_page_digests(path)
        if expected:
            result = self._native_if_complete(path, expected)
            if result is not None:
                return result
        check_memory()
        return self.standard.convert(path)

    def _native_if_complete(self, path, expected):
        from docling.datamodel.base_models import ConversionStatus
        from docling.exceptions import ConversionError

        check_memory()
        try:
            result = self.native.convert(path, raises_on_error=False)
        except ConversionError:
            return None
        if result.status != ConversionStatus.SUCCESS or set(result.document.pages) != set(
            range(1, len(expected) + 1)
        ):
            return None
        pages = defaultdict(list)
        for item in result.document.texts:
            if len(item.prov) != 1 or not 1 <= item.prov[0].page_no <= len(expected):
                return None
            pages[item.prov[0].page_no].append(item)
        for page_no, digest in enumerate(expected, start=1):
            items = pages[page_no]
            if _text_digest(" ".join(item.text for item in items)) != digest:
                return None
            # A PDF text object can span several distant table cells.
            page = result.document.pages[page_no]
            boxes = (
                item.prov[0].bbox.to_bottom_left_origin(page.size.height).as_tuple()
                for item in items
            )
            if not _single_column(boxes, page.size.width):
                return None
        return result
