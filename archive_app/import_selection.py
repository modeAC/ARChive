"""Local source selection and deterministic traversal for the web importer."""

import json
import os
import subprocess
import sys
from pathlib import Path

from werkzeug.exceptions import BadRequest, ServiceUnavailable

from archive_app.document_metadata import canonical_source_path


def pick_paths(kind):
    if kind not in ("files", "folder"):
        raise BadRequest("Choose files or a folder.")
    if sys.platform != "darwin":
        raise ServiceUnavailable("The native picker requires macOS. Enter a file or folder path.")
    # Only fixed program text crosses into osascript. JSON preserves newlines in filenames.
    choose = (
        '[app.chooseFolder({withPrompt:"Choose a folder to import into ARChive"})]'
        if kind == "folder"
        else 'app.chooseFile({multipleSelectionsAllowed:true,withPrompt:"Choose files to import into ARChive"})'
    )
    script = f"""
    function run() {{
      const app = Application.currentApplication();
      app.includeStandardAdditions = true;
      try {{
        const selection = {choose};
        return JSON.stringify(selection.map(path => path.toString()));
      }} catch (e) {{
        if (e.errorNumber === -128) return "[]";
        throw e;
      }}
    }}
    """
    try:
        completed = subprocess.run(
            ["/usr/bin/osascript", "-l", "JavaScript", "-e", script],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        return [str(canonical_source_path(path)) for path in json.loads(completed.stdout)]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ServiceUnavailable(
            "The native picker is unavailable. Enter a file or folder path."
        ) from exc


def source_paths(values):
    if not isinstance(values, list) or not values:
        raise BadRequest("Choose at least one file or folder.")
    try:
        if any(
            not isinstance(value, str) or not value.strip() or "\x00" in value for value in values
        ):
            raise ValueError
        return list(
            dict.fromkeys(canonical_source_path(Path(value).expanduser()) for value in values)
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise BadRequest("Enter a valid file or folder path.") from exc


def import_entries(selections, formats):
    """Return (canonical path, logical folder, error) for each source, plus skipped count."""
    entries = {}
    skipped = 0
    for root, destination in selections:
        if root.is_dir():
            collection_root = (
                [*destination, root.name] if destination is not None and root.name else destination
            )

            def logical_folder(directory):
                if collection_root is None:
                    return None
                return [*collection_root, *directory.relative_to(root).parts]

            def scan_error(exc):
                failed = Path(exc.filename)
                parent = destination if failed == root else logical_folder(failed.parent)
                entries[failed] = (parent, exc.strerror)

            for current, dirs, files in os.walk(root, onerror=scan_error):
                dirs.sort()
                parent = Path(current)
                folder = logical_folder(parent)
                for name in sorted(files):
                    file = parent / name
                    if file.suffix.lower() not in formats:
                        skipped += 1
                        continue
                    try:
                        target = canonical_source_path(file)
                    except (OSError, RuntimeError) as exc:
                        entries[file] = (folder, str(exc))
                        continue
                    if target.suffix.lower() not in formats:
                        skipped += 1
                        continue
                    entries.setdefault(target, (folder, None))
        else:
            error = None
            if not root.is_file():
                error = "Source is unavailable."
            elif root.suffix.lower() not in formats:
                error = "Unsupported file type. Choose PDF, DOCX, Markdown or text."
            entries.setdefault(root, (destination, error))
    return [(path, *values) for path, values in entries.items()], skipped


def pick_save_path(filename):
    """Return a user-selected filename. The archive writer enforces create-only."""
    if sys.platform != "darwin":
        raise ServiceUnavailable("The native Save As picker requires macOS.")
    script = """
    function run(argv) {
      const app = Application.currentApplication();
      app.includeStandardAdditions = true;
      try {
        return JSON.stringify(app.chooseFileName({withPrompt:"Save DOCX as a new file",
          defaultName:argv[0]}).toString());
      } catch (e) { if (e.errorNumber === -128) return "null"; throw e; }
    }"""
    try:
        result = subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", script, filename],
                                capture_output=True, text=True, timeout=300, check=True)
        value = json.loads(result.stdout)
        return Path(value) if value else None
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ServiceUnavailable("The native Save As picker is unavailable.") from exc
