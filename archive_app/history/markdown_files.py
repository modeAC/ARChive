"""Text encoding and managed filenames for Markdown pages."""

from archive_app.history.store import HistoryError

LIMIT = 1024 * 1024


def text_of(data):
    if len(data) > LIMIT:
        raise HistoryError(413, "page_too_large", "Markdown must fit in 1 MiB.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HistoryError(422, "encoding", "This file needs UTF-8 encoding for editing.") from exc
    return text.replace("\r\n", "\n").replace("\r", "\n")


def encoded_edit(original, normalized):
    # A no-op must preserve even mixed line endings. Keep the original convention on edits.
    if text_of(original) == normalized.decode():
        return original
    first_line = original.splitlines(keepends=True)[:1]
    if first_line and first_line[0].endswith(b"\r\n"):
        normalized = normalized.replace(b"\n", b"\r\n")
    elif first_line and first_line[0].endswith(b"\r"):
        normalized = normalized.replace(b"\n", b"\r")
    data = (b"\xef\xbb\xbf" if original.startswith(b"\xef\xbb\xbf") else b"") + normalized
    text_of(data)
    return data


def managed_path(store, doc, title):
    # The UUID prevents collisions. Titles can contain slashes or exceed a filesystem component.
    name = (
        title.replace("/", "-").replace("\x00", "").encode()[:180].decode(errors="ignore") or "Page"
    )
    return store.path.parent / "pages" / doc / (name + ".md")
