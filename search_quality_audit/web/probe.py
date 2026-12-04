"""Offline Flask/LanceDB probes. --bridge also serves the browser driver over stdin/stdout."""
import argparse
import base64
import json
import math
import os
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import web_app
from archive_app.archive_db import VectorHandler
from archive_app.catalog_search import referenced_catalog_paths
from config import config

EAST = "casebook/allowed/east/guide.md"
WEST = "casebook/allowed/west/guide.md"
HIDDEN = "casebook/allowed/zeta/April notes - draft (3).md"
DECOY = "casebook/allowed/other/folder.md"
OUTSIDE = "casebook/outside/guide.md"
# The German and out-of-folder rows outrank every English row before a filter.
ROWS = {
    EAST: ("en", .60, "The service code is ochre."),
    WEST: ("en", .72, "The service code is umber."),
    HIDDEN: ("en", .84, "The service code is opal."),
    DECOY: ("de", .96, "The service code is silver."),
    OUTSIDE: ("en", .99, "The service code is azure."),
}
LIST = "List English files."
COUNT = "Of those, how many are there?"
GUIDES = "List files named guide.md."
FRESH = "Which file has the leading service code in the current folder?"
PLURAL = "What service code do those files mention?"
ELLIPSIS = "Of those, which service code is mentioned?"
QUOTED = 'Name the file about umber with a quoted file reference.'
UNQUOTED = 'Name the file about umber with an unquoted file reference.'
BASENAME_QUOTED = "Name the opal file using its quoted filename."
BASENAME_BARE = "Name the opal file using its bare filename."
DUPLICATE = 'Name the guide by basename.'
MISSING = 'Name the file in the answer even if it is absent.'
SINGLE = "Locate April notes - draft (3).md."
SINGULAR = "What service code does that document mention?"
DATES = "Count files after applying my filters."
EMPTY_LIST = "List files named missing.md."
FTS_FOLLOW = "What does it say about opal in those files?"
FILTERS = {"path": "casebook/allowed/"}
ROUTES = {
    LIST: ("search_documents", dict(op="list", language="en")),
    COUNT: ("search_documents", dict(op="count", within_previous=True)),
    GUIDES: ("search_documents", dict(op="list", exact_filename="guide.md")),
    SINGLE: ("search_documents", dict(op="list", exact_filename=Path(HIDDEN).name)),
    DATES: ("search_documents", dict(op="count")),
    EMPTY_LIST: ("search_documents", dict(op="list", exact_filename="missing.md")),
    FTS_FOLLOW: ("vector_search", dict(query="opal")),
}
PROSE = {
    QUOTED: f'The file is "{WEST}".',
    UNQUOTED: f'The file is {WEST}.',
    BASENAME_QUOTED: f'The file is "{Path(HIDDEN).name}".',
    BASENAME_BARE: f"The file is {Path(HIDDEN).name}.",
    DUPLICATE: "The file is guide.md.",
    MISSING: "The file is nowhere/ghost.md.",
}


def vector(score):
    return [score, math.sqrt(1 - score * score)] + [0.] * (config.embedding_dimensions - 2)


class FixedEncoder:
    def process_query(self, query):
        return vector(1)


class ScriptedModel:
    """Supply fixed first tool calls and answers; production code executes them."""

    def bind_tools(self, offered):
        return self

    def invoke(self, messages):
        latest = messages[-1]
        if messages[0].text.startswith("Answer the question using only"):
            payload, _, _ = latest.text.partition("\n\nQuestion: ")
            passages = json.loads(payload)
            path = passages[0]["path"]
            return AIMessage(content=json.dumps(
                dict(answer=ROWS[path][2], quote=ROWS[path][2], chunk_id="c0")
            ))
        human = next(m.text for m in reversed(messages) if isinstance(m, HumanMessage))
        question = json.loads(human)["current_request"] if human.startswith("{") else human
        if isinstance(latest, ToolMessage):
            return AIMessage(content=PROSE.get(question, "No verified passage."))
        # Use the same semantic query in all service-code cases to isolate scope.
        query = ("service code" if question not in PROSE else
                 HIDDEN if question in (BASENAME_QUOTED, BASENAME_BARE) else WEST)
        name, args = ROUTES.get(question, ("vector_search", {"query": query}))
        return AIMessage(content="", tool_calls=[dict(name=name, args=args, id="fixed")])


def candidate_scope(question, previous, db, allowed):
    """Paired diagnostic only. Reuse existing plural resolution for leading 'Of those,'."""
    rewritten = re.sub(r"^of those,\s+", "Those files: ", question, flags=re.I)
    return referenced_catalog_paths(rewritten, previous, db, allowed)


class Fixture:
    def __init__(self, stack):
        directory = Path(stack.enter_context(TemporaryDirectory()))
        self.db = VectorHandler(str(directory / "index"))
        original_root = directory / "originals"
        for index, (path, (language, score, text)) in enumerate(ROWS.items(), 1):
            self.db.write([dict(path=path, chunk_id="c0", text=text, embedding_text=text,
                                vector=vector(score), metadata=dict(language=language))])
            original = original_root / path
            original.parent.mkdir(parents=True, exist_ok=True)
            original.write_text(text, encoding="utf-8")
            # Fixture timestamps need to be fixed and independent of the machine's clock.
            self.db.documents.update(where=f"path = '{path}'", values_sql={
                "modified_at": f"TIMESTAMP '2025-01-0{index}T00:00:00Z'",
                "created_at": f"TIMESTAMP '2024-12-0{index}T00:00:00Z'",
            })
        stack.enter_context(patch.object(web_app, "db", return_value=self.db))
        stack.enter_context(patch.object(web_app, "embedder", return_value=FixedEncoder()))
        stack.enter_context(patch.object(web_app, "model", return_value=ScriptedModel()))
        stack.enter_context(patch.object(web_app, "ROOT", original_root))
        stack.enter_context(patch.object(web_app, "urlopen", side_effect=OSError("offline")))
        self.new_session()

    def new_session(self):
        self.client = web_app.app.test_client()
        assert self.client.get("/").status_code == 200

    def begin(self, query=LIST, **changes):
        body = dict(mode="agent", query=query, filters=FILTERS, max_documents=1,
                    min_similarity=None, verified_quotes=True, passage_mode="best",
                    include_excerpts=True)
        return self.post("/api/search", body | changes)

    def follow(self, query, **changes):
        # Same request fields as the JS Chat form.
        return self.post("/api/search", dict(mode="chat", query=query, passage_mode="best",
                                             verified_quotes=True) | changes)

    def post(self, url, data):
        response = self.client.post(url, json=data)
        assert response.status_code == 200, (response.status_code, response.json)
        return response.json

    def enter_chat(self, turn):
        history = self.post("/api/conversation", dict(action="continue", search_id=turn["search_id"]))
        assert history == [{k: v for k, v in turn.items() if k != "search_id"}]


def refs(turn):
    return [d["path"] for d in turn["catalog"]["documents"]]


def probe(fix):
    results = []
    def record(case, expected, observed, **details):
        results.append(dict(case=case, passed=expected == observed, expected=expected,
                            observed=observed, **details))

    search = fix.begin()
    record("filter_and_cap_agent", [3, [EAST]], [search["catalog"]["total"], refs(search)])
    fix.enter_chat(search)
    follow = fix.follow(COUNT)
    record("filter_and_cap_continue_then_chat", [3, [EAST]], [follow["catalog"]["total"], refs(follow)])
    record("catalog_transcript_round_trip", follow, fix.client.get("/api/conversation").json[-1])

    for treatment in ("baseline", "candidate"):
        with ExitStack() as stack:
            if treatment == "candidate":
                stack.enter_context(patch("archive_app.agent_handler.referenced_catalog_paths", candidate_scope))
            for case, first, question, wanted, restrictions, threshold in [
                ("explicit_plural_hidden", LIST, PLURAL, HIDDEN, FILTERS, None),
                ("ellipsis_hidden", LIST, ELLIPSIS, HIDDEN, FILTERS, None),
                ("fresh_content_in_ui_scope", LIST, FRESH, DECOY, FILTERS, None),
                ("singular_exact_punctuation", SINGLE, SINGULAR, HIDDEN, FILTERS, None),
                ("empty_catalog_explicit_plural", EMPTY_LIST, PLURAL, None, FILTERS, None),
                ("empty_catalog_ellipsis", EMPTY_LIST, ELLIPSIS, None, FILTERS, None),
                ("empty_ui_scope", LIST, ELLIPSIS, None, {"filename": "absent"}, None),
                ("continued_similarity_cutoff", LIST, PLURAL, None, FILTERS, .90),
                ("continued_cutoff_control", LIST, PLURAL, HIDDEN, FILTERS, .80),
            ]:
                fix.new_session()
                first_turn = fix.begin(first, filters=restrictions, min_similarity=threshold)
                fix.enter_chat(first_turn)
                # A high cutoff alone allows an FTS recovery. The scripted keyword fallback
                # uses a term absent from all rows so the vector cutoff can be measured.
                if threshold is not None:
                    with patch.dict(ROUTES, {question: ("vector_search", {"query": "qzxvnone"})}):
                        turn = fix.follow(question)
                else:
                    turn = fix.follow(question)
                path = turn.get("citation", {}).get("path")
                record(case + "_" + treatment, wanted, path, initial_refs=refs(first_turn),
                       initial_total=first_turn["catalog"]["total"], tools=turn["search_tools"],
                       hits=[h["path"] for h in turn["hits"]], answer=turn["answer"])
                if path:
                    doc = fix.client.get("/api/document", query_string=dict(path=path)).json
                    assert doc["rows"] == [dict(chunk_id="c0", text=ROWS[path][2])]
    fix.new_session()
    first = fix.begin()
    fix.enter_chat(first)
    repeated = [fix.follow(PLURAL), fix.follow(PLURAL)]
    record("repeat_same_plural_after_content", [HIDDEN, HIDDEN],
           [t.get("citation", {}).get("path") for t in repeated], turns=[t["query"] for t in repeated])
    fix.new_session()
    first = fix.begin(min_similarity=.9)
    fix.enter_chat(first)
    fallback = fix.follow(FTS_FOLLOW)
    record("hidden_member_via_fts_with_strict_vector_cutoff",
           [HIDDEN, ["vector_search", "keyword_search"]],
           [fallback.get("citation", {}).get("path"), fallback["search_tools"]])
    for case, query, wanted in [("quoted", QUOTED, WEST), ("unquoted", UNQUOTED, WEST),
                                 ("quoted_basename", BASENAME_QUOTED, HIDDEN),
                                 ("bare_basename", BASENAME_BARE, HIDDEN),
                                 ("ambiguous", DUPLICATE, None), ("absent", MISSING, None)]:
        fix.new_session()
        turn = fix.begin(query, verified_quotes=False)
        record("ordinary_prose_machine_reference_" + case, wanted, turn.get("citation", {}).get("path"),
               answer=turn["answer"], hits=[h["path"] for h in turn["hits"]])
    fix.new_session()
    search = fix.begin(GUIDES, max_documents=4)
    record("duplicate_basenames_list", [EAST, WEST], refs(search))
    for path in refs(search):
        reader = fix.client.get("/api/document", query_string=dict(path=path)).json
        original = fix.client.get("/api/document", query_string=dict(path=path, original=1))
        record("reader_" + Path(path).parent.name, [True, ROWS[path][2], ROWS[path][2]],
               [reader["original"], reader["rows"][0]["text"], original.get_data(as_text=True)])
    all_filters = dict(filename="guide", path="casebook/allowed", language="en",
                       created_from="2024-12-02", created_before="2024-12-03",
                       modified_from="2025-01-02", modified_before="2025-01-03")
    first = fix.begin(DATES, filters=all_filters)
    fix.enter_chat(first)
    second = fix.follow(COUNT)
    record("all_seven_ui_fields_before_after", [[WEST], [WEST]], [refs(first), refs(second)])
    stale = fix.client.post("/api/conversation", json=dict(action="continue", search_id=first["search_id"]))
    record("consumed_search_cannot_be_replayed", 409, stale.status_code)
    fix.post("/api/conversation", {"action": "reset"})
    record("reset_clears_transcript", [], fix.client.get("/api/conversation").json)
    fresh = fix.follow(DATES)
    record("reset_releases_filter_and_cap", [5, 5], [fresh["catalog"]["total"], len(refs(fresh))])
    return results


def bridge(fix):
    # The headless browser makes an HTTP request. Playwright transports it over
    # this pipe to the actual Flask test client, which maintains its own session.
    for line in sys.stdin:
        req = json.loads(line)
        response = fix.client.open(req["url"], method=req["method"], data=req.get("body"),
                                   content_type="application/json" if req.get("body") else None)
        print(json.dumps(dict(id=req["id"], status=response.status_code,
                              type=response.content_type, body=base64.b64encode(response.data).decode())),
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with ExitStack() as stack:
        fixture = Fixture(stack)
        if args.bridge:
            bridge(fixture)
        else:
            cases = probe(fixture)
            output = json.dumps(cases, indent=2, ensure_ascii=False) + "\n"
            if args.output:
                args.output.write_text(output, encoding="utf-8")
            else:
                print(output, end="")
