import math
import re
from collections import Counter
from itertools import islice, zip_longest
from pathlib import PureWindowsPath

from archive_app.document_metadata import display_filename
from config import config


def retrieve_passages(
    db, query, *, chunk_limit=None, document_limit=None, passage_mode="best", **filters
):
    if document_limit is None:
        if passage_mode != "best":
            raise ValueError("Expanded passage selection requires a document_limit")
        return db.search(
            query, config.result_limit if chunk_limit is None else chunk_limit, **filters
        )
    if chunk_limit is not None:
        raise ValueError("Choose either chunk_limit or document_limit")
    if passage_mode not in ("best", "ranked", "neighbors"):
        raise ValueError("Unknown passage selection")
    if document_limit < 1:
        return []

    if getattr(type(db), "search_distinct", None) is not None:
        anchors = db.search_distinct(query, document_limit, **filters)
        return _expand_anchors(db, query, anchors, passage_mode, filters)

    fetch = document_limit
    while True:
        candidates = db.search(query, fetch, **filters)
        by_path = {}
        for hit in candidates:
            by_path.setdefault(hit["path"], hit)
        if len(by_path) >= document_limit or len(candidates) < fetch:
            break
        fetch *= 2

    anchors = list(islice(by_path.values(), document_limit))
    return _expand_anchors(db, query, anchors, passage_mode, filters)


def _expand_anchors(db, query, anchors, passage_mode, filters):
    if passage_mode == "best":
        return anchors

    passages = []
    for anchor in anchors:
        path = anchor["path"]
        extraction = anchor.get("extraction_id")
        if passage_mode == "ranked":
            scoped = {**filters, "source_path": path}
            rows = db.search(query, config.ranked_per_document, **scoped)
            passages.extend([r for r in rows if r.get("extraction_id") == extraction] or [anchor])
        else:
            index = int(anchor["chunk_id"].removeprefix("c"))
            radius = config.neighbor_radius
            ids = [f"c{i}" for i in range(max(0, index - radius), index + radius + 1)]
            neighbors = {
                r["chunk_id"]: r
                for r in db.read_chunks(path, ids)
                if r.get("extraction_id") == extraction
            }
            neighbors[anchor["chunk_id"]] = anchor
            passages.extend(neighbors[cid] for cid in ids if cid in neighbors)
    return passages


def vector_search(
    query, embedder, db, *, chunk_limit=None, document_limit=None, passage_mode="best", **filters
):
    if not query.strip():
        return []
    if document_limit is None and passage_mode != "best":
        raise ValueError("Expanded passage selection requires a document_limit")
    if chunk_limit is not None and document_limit is not None:
        raise ValueError("Choose either chunk_limit or document_limit")
    if passage_mode not in ("best", "neighbors", "ranked"):
        raise ValueError("Unknown passage selection")

    limit = document_limit if document_limit is not None else chunk_limit
    limit = config.result_limit if limit is None else limit
    if limit < 1:
        return []

    allowed = filters.get("source_paths")
    if allowed is not None:
        filters["source_paths"] = allowed = tuple(allowed)
        if not allowed:
            return []

    literal = query.casefold().replace("\\", "/")
    matches = []
    if "/" in literal and not filters.get("source_path"):
        paths = allowed if allowed is not None else (row["path"] for row in db.search_documents())
        for path in paths:
            parts = PureWindowsPath(path).parts
            if len(parts) >= 2:
                tail = "/".join(parts[-2:]).casefold()
                if re.search(r"(?<![\w.-])" + re.escape(tail) + r"(?![\w.-])", literal):
                    matches.append(path)

    vector = embedder.process_query(query)
    depth = (
        limit if matches or filters.get("source_path") else limit * config.filename_pool_multiplier
    )
    budget = {"document_limit": depth} if document_limit is not None else {"chunk_limit": depth}
    hits = retrieve_passages(db, vector, **budget, **filters)

    if matches and hits:
        scoped = {**filters, "source_paths": matches}
        promoted = db.search(vector, 1, **scoped)
        if promoted:
            first = promoted[0]
            hits = [first] + [
                h
                for h in hits
                if h["path"] != first["path"]
                or (document_limit is None and h["chunk_id"] != first["chunk_id"])
            ]
    elif not filters.get("source_path"):
        query_terms = set(re.findall(r"[^\W_]+", query.casefold()))

        def score(hit):
            stem = PureWindowsPath(
                hit.get("filename") or display_filename(hit["path"])
            ).stem.casefold()
            terms = set(re.findall(r"[^\W_]+", stem))
            overlap = len(query_terms & terms) / max(1, len(query_terms | terms))
            weight = config.filename_weight
            return (1 - weight) * hit["similarity"] + weight * overlap

        hits.sort(key=score, reverse=True)

    selected = _expand_anchors(db, vector, hits[:limit], passage_mode, filters)
    return [
        {**hit, "filename": hit.get("filename") or display_filename(hit["path"])}
        for hit in selected
    ]


def keyword_search(queries, db, *, chunk_limit=None, document_limit=None, **options):
    terms = dict.fromkeys(q.strip() for q in queries if q.strip())
    group_by_file = document_limit is not None
    limit = (
        document_limit
        if group_by_file
        else (config.result_limit if chunk_limit is None else chunk_limit)
    )

    rankings = []
    for term in terms:
        groups = {}
        for hit in retrieve_passages(
            db, term, chunk_limit=chunk_limit, document_limit=document_limit, **options
        ):
            key = hit["path"] if group_by_file else (hit["path"], hit["chunk_id"])
            groups.setdefault(key, []).append(hit)
        rankings.append(groups.items())

    selected = {}
    for group in zip_longest(*rankings):
        for result in group:
            if result is not None:
                key, passages = result
                selected.setdefault(key, passages if group_by_file else passages[:1])
    return [hit for passages in islice(selected.values(), max(0, limit)) for hit in passages]


def lexical_scores(query, hits):
    """BM25 over the retrieved pool, using unicode word tokens"""
    if not hits:
        return []

    terms = sorted(set(re.findall(r"\w+", query.casefold())))
    docs = [Counter(re.findall(r"\w+", hit["text"].casefold())) for hit in hits]
    lengths = [sum(doc.values()) for doc in docs]
    average = sum(lengths) / len(docs) or 1

    weights = {}
    for term in terms:
        frequency = sum(term in doc for doc in docs)
        weights[term] = math.log1p((len(docs) - frequency + 0.5) / (frequency + 0.5))

    return [
        sum(
            weights[t] * doc[t] * 2.2 / (doc[t] + 1.2 * (0.25 + 0.75 * size / average))
            for t in terms
            if t in doc
        )
        for doc, size in zip(docs, lengths)
    ]


def rerank_hits(query, hits):
    """Fuse incoming vector rank with BM25"""
    scores = lexical_scores(query, hits)
    lexical_order = sorted(range(len(hits)), key=scores.__getitem__, reverse=True)
    lexical_rank = {index: rank for rank, index in enumerate(lexical_order, 1)}
    order = sorted(
        range(len(hits)), key=lambda i: 1 / (61 + i) + 1 / (60 + lexical_rank[i]), reverse=True
    )
    return [hits[i] for i in order]


def merge_top_chunks(hits, document_limit=config.result_limit, *, relevance_first=False):
    by_file = {}
    generations = {}
    seen = set()
    for rank, hit in enumerate(hits):
        path = hit["path"]
        index = int(hit["chunk_id"].removeprefix("c"))
        if (path, index) in seen:
            continue
        if path not in by_file and len(by_file) >= document_limit:
            continue
        extraction = hit.get("extraction_id")
        if generations.setdefault(path, extraction) != extraction:
            continue
        by_file.setdefault(path, []).append((index, rank, hit))
        seen.add((path, index))
        if len(seen) == config.evidence_chunks:
            break

    groups = []
    for chunks in by_file.values():
        previous = None
        for index, rank, hit in sorted(chunks):
            if previous is None or index != previous + 1:
                group = []
                groups.append(group)
            group.append((rank, hit))
            previous = index

    passages = []
    for group in sorted(
        groups, key=lambda g: (0 if relevance_first else -len(g), min(rank for rank, _ in g))
    ):
        first = group[0][1]
        ids = [hit["chunk_id"] for _, hit in group]
        text = "\n\n".join(f"[{hit['chunk_id']}] {hit['text']}" for _, hit in group)
        passage = {"path": first["path"], "chunk_id": ids[0], "chunk_ids": ids, "passage": text}
        refs = {hit["chunk_id"]: hit["evidence_ref"] for _, hit in group if hit.get("evidence_ref")}
        if refs:
            passage["evidence_refs"] = refs
        scores = [hit["similarity"] for _, hit in group if "similarity" in hit]
        if scores:
            passage["similarity"] = max(scores)
        passages.append(passage)
    return passages
