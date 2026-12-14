"""Structured catalog tool for document-level searches."""
import re
from datetime import datetime
from pathlib import PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict

from archive_app.document_metadata import language_code

LANGUAGES = dict(english="en", french="fr", german="de", spanish="es", ukrainian="uk", polish="pl")


class InvalidCatalogDate(ValueError):
    pass


class IncompleteCatalogSelection(ValueError):
    def __init__(self):
        super().__init__(
            "This saved conversation lacks the full selection or its original filters. "
            "Run the file lookup again."
        )


class CatalogQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    op: Literal["count", "list"]
    filename: str = ""
    exact_filename: str = ""
    extension: str = ""
    language: str = ""
    path: str = ""
    folder: str = ""
    created_from: str = ""
    created_before: str = ""
    modified_from: str = ""
    modified_before: str = ""
    within_previous: bool = False


def filename_pattern(name):
    """Allow flexible spacing around hyphens and parentheses in a complete filename."""
    parts = re.split(r"([()-])", name)
    patterns = [r"\s+".join(map(re.escape, part.split())) for part in parts if part.strip()]
    return r"\s*".join(patterns)


def matching_rows(db, filters, within, allowed_paths):
    allowed = set(allowed_paths) if allowed_paths is not None else None

    def matches(criteria):
        params = criteria.copy()
        component = params.pop("folder", "").strip("/\\").casefold()
        extension = params.pop("extension", None)
        exact = params.pop("exact_filename", None)
        if extension and "filename" not in params:
            params["filename"] = "." + extension
        rows = db.search_documents(**params)
        if extension:
            rows = [row for row in rows if row["filename"].casefold().endswith("." + extension)]
        if allowed is not None:
            rows = [row for row in rows if row["path"] in allowed]
        if component:

            def in_folder(row, name):
                parts = row.get("folder", PureWindowsPath(row["path"]).parent.parts)
                return any(part.casefold() == name for part in parts)

            found = [row for row in rows if in_folder(row, component)]
            if not found and component in LANGUAGES:
                found = [row for row in rows if in_folder(row, LANGUAGES[component])]
                # Other filters can hide every file in an existing literal folder.
                if found and params:
                    inventory = db.search_documents()
                    if any(
                        in_folder(row, component)
                        for row in inventory
                        if allowed is None or row["path"] in allowed
                    ):
                        return []
            rows = found
        if exact:
            name = exact.casefold()
            literal = [row for row in rows if row["filename"].casefold() == name]
            if literal:
                return literal
            pattern = re.compile(filename_pattern(name))
            rows = [row for row in rows if pattern.fullmatch(row["filename"].strip().casefold())]
        return rows

    for criteria in within:
        allowed = {row["path"] for row in matches(criteria)}
    return matches(filters)


def intersect_paths(paths, allowed):
    if paths is None:
        return allowed
    if allowed is None:
        return paths
    allowed = set(allowed)
    return [p for p in paths if p in allowed]


def selected_paths(previous, allowed):
    if "selected_paths" in previous:
        return intersect_paths(previous["selected_paths"], allowed)
    documents = previous["documents"]
    if len(documents) != previous["total"]:
        raise IncompleteCatalogSelection()
    return intersect_paths([doc["path"] for doc in documents], allowed)


def catalog_tool(db, allowed_paths, limit, previous, *, action=None, question=""):
    from langchain_core.tools import tool

    if allowed_paths is not None:
        allowed_paths = list(allowed_paths)

    @tool("search_documents", args_schema=CatalogQuery)
    def search_documents(op, within_previous=False, **params):
        """Count or list archive files using metadata. filename is a name substring,
        exact_filename a complete basename, extension a file type like pdf, language
        an ISO code like uk, folder a directory name, path a path substring.
        Date ranges use ISO timestamps with exclusive upper bounds. Set within_previous
        for refinements of a previous catalog result. Omit unused fields."""
        filters = {k: v.strip() for k, v in params.items() if v.strip()}
        if question and (name := filters.get("exact_filename")):
            # The router can collapse spaces in a filename that the user spelled exactly.
            pattern = r"(?<!\w)" + filename_pattern(name) + r"(?!\w|\.\w)"
            spellings = set(re.findall(pattern, question, re.I))
            if len(spellings) == 1:
                filters["exact_filename"] = spellings.pop()
        if "extension" in filters:
            ext = filters["extension"].lower().lstrip(".")
            if not re.fullmatch(r"[a-z0-9]+", ext):
                raise ValueError("Expected a file extension such as pdf")
            filters["extension"] = ext
        if "language" in filters:
            value = filters["language"].casefold()
            filters["language"] = LANGUAGES.get(value) or language_code(value)
            if not filters["language"]:
                raise ValueError("Expected a primary language code such as uk")
        for key, value in filters.items():
            if key.startswith(("created_", "modified_")):
                try:
                    datetime.fromisoformat(value)
                except ValueError as exc:
                    raise InvalidCatalogDate(f"Invalid calendar date {value}.") from exc

        within = []
        outer = scope = allowed_paths
        continuing = previous and (within_previous or action in ("refine", "replace"))
        if continuing:
            outer = intersect_paths(previous.get("outer_paths"), allowed_paths)
            within = list(previous.get("within", []))
            prior = previous["filters"]
            changed = {key for key in prior.keys() & filters.keys() if filters[key] != prior[key]}
            if action == "replace":
                if "outer_paths" not in previous:
                    raise IncompleteCatalogSelection()
                scope = outer
                within = [
                    {k: v for k, v in clause.items() if k not in changed} for clause in within
                ]
                within = [clause for clause in within if clause]
            else:
                scope = selected_paths(previous, outer)
                if changed:
                    within.append(prior)
            filters = {**prior, **filters}
        answer, result = catalog_result(db, filters, within, scope, limit, op)
        # A refinement of an old save cannot reconstruct the original UI restrictions.
        if not continuing or "outer_paths" in previous:
            result["outer_paths"] = outer
        return answer, result

    return search_documents


def catalog_result(db, filters, within, allowed_paths, limit, op):
    rows = matching_rows(db, filters, within, allowed_paths)
    total = len(rows)
    documents = [
        {key: row[key] for key in ("path", "filename", "language")} for row in rows[:limit]
    ]
    answer = str(total) if op == "count" else "\n".join(row["path"] for row in documents)
    if op == "list" and not documents:
        answer = "No matching files."
    if op == "list" and total > limit:
        answer += f"\nShowing {limit} of {total} matching files."
    return answer, dict(
        op=op,
        filters=filters,
        within=within,
        total=total,
        documents=documents,
        selected_paths=[row["path"] for row in rows],
    )


def selection_action(question, previous):
    if previous is None:
        return None
    # Quoted search terms may themselves be words such as "those files".
    q = re.sub(
        r""""[^"]*"|“[^”]*”|‘[^’]*’|`[^`]*`|(?<!\w)'[^']*'(?!\w)""", " ", question.casefold()
    )
    if re.search(
        r"^\s*(?:please )?start over\b|\b(?:in|across|from|throughout) (?:my |the )?"
        r"(?:entire|whole) archive\b|\bacross (?:the archive|all folders)\b",
        q,
    ):
        return "fresh"
    if re.match(
        r"\s*(?:(?:please |(?:and |what )?if we |can (?:we|you) )?switch\b|"
        r"(?:keep|use)\b.*\bin place of\b)",
        q,
    ):
        return "replace"
    plural = re.search(
        r"\b(?:(?:those|these) (?:files|documents|chapters|pdfs)|(?:of|among) (?:those|them)|"
        r"(?:that|this|the same|the previous) (?:selection|list|set)|keep that language|"
        r"(?:do|did) they (?:say|mention|cover|discuss)|ці (?:файли|документи)|ces (?:fichiers|documents))\b",
        q,
    )
    singular = previous["total"] == 1 and re.search(
        r"\b(?:(?:that|this|the same) (?:file|document|chapter)|does it (?:say|mention|cover|discuss))\b",
        q,
    )
    if plural or singular:
        # Restrict tool choice only for an explicit question about the contents.
        if re.search(
            r"\b(?:files?|documents?|chapters?|they|it) (?:say|discuss|describe|explain)\b|"
            r"^\s*according to [^,]+,\s*(?:what|where|when|how)\b[^?]*\b(?:do|should|can|must) (?:i|we)\b",
            q,
        ):
            return "read"
        return "refine"
    return None


def referenced_catalog_paths(question, previous, db, allowed):
    if selection_action(question, previous) in ("read", "refine"):
        return selected_paths(previous, allowed)
    return None
