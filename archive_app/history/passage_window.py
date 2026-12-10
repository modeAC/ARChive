"""Shared HTTP passage window parameters."""

from flask import request

from archive_app.history.store import HistoryError


def parameters():
    view = request.args.get("view")
    if view not in {"meta", "window"}:
        return None
    if view == "meta":
        return {"limit": 0}
    selected = [(name, request.args[name]) for name in ("anchor", "before", "after")
                if name in request.args]
    try:
        limit = int(request.args.get("limit", "100"))
        if len(selected) > 1 or not 1 <= limit <= 100:
            raise ValueError
    except ValueError:
        raise HistoryError(400, "invalid_window", "Supply one passage anchor and a limit of 1–100.") from None
    mode, anchor = selected[0] if selected else ("anchor", None)
    return dict(limit=limit, mode=mode, anchor=anchor, generation=request.args.get("generation"))


def envelope(rows, before, after, generation, key):
    return dict(rows=rows, previous=rows[0][key] if before and rows else None,
                next=rows[-1][key] if after and rows else None, generation=generation)
