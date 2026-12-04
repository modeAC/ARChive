"""Run offline from the repository root with python -m search_quality_audit.catalog.run."""
import json
import re
import sys
import tempfile
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path, PureWindowsPath
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from archive_app import catalog_search
from archive_app.agent_handler import AgentHandler
from config import config
import web_app
from .cases import ALL, CASES, PDF, REFS
from .fixture import ROWS, build_db, paths

OUT = Path(__file__).resolve().parent
MATCH = catalog_search.matching_rows
REFERENCE = catalog_search.referenced_catalog_paths
CATALOG = catalog_search.catalog_tool


def selection(ids):
    return None if ids is None else paths(ids)


def snapshot_tool(db, allowed, limit, previous, **options):
    @tool("search_documents", args_schema=catalog_search.CatalogQuery)
    def search_documents(op, within_previous=False, **params):
        """Run the production lookup while retaining full membership for the next refinement."""
        scope = allowed
        if within_previous and previous and "selected_paths" in previous:
            scope = [p for p in previous["selected_paths"] if allowed is None or p in allowed]
        args = dict(op=op, within_previous=within_previous, **params)
        answer, result = CATALOG(db, scope, limit, previous, **options).invoke(args)
        matches = MATCH(db, result["filters"], result["within"], scope)
        result["selected_paths"] = [row["path"] for row in matches]
        return answer, result
    return search_documents


def exact_literal_first(db, filters, within, allowed_paths):
    rows = MATCH(db, filters, within, allowed_paths)
    if name := filters.get("exact_filename"):
        literal = [r for r in rows if r["filename"].casefold() == name.casefold()]
        if literal:
            return literal
    return rows


def folder_resolved_first(db, filters, within, allowed_paths):
    rows = MATCH(db, filters, within, allowed_paths)
    component = filters.get("folder", "").strip("/\\").casefold()
    if component not in catalog_search.LANGUAGES:
        return rows

    def has_component(row):
        return component in [p.casefold() for p in PureWindowsPath(row["path"]).parent.parts]

    # Deliberately simple measurement implementation: decide if a literal component is
    # available before applying the other predicates, inside the permitted UI scope.
    inventory = db.search_documents()
    if allowed_paths is not None:
        inventory = [r for r in inventory if r["path"] in allowed_paths]
    if any(has_component(r) for r in inventory):
        return [r for r in rows if has_component(r)]
    return rows


def scope_pronoun(question, prior, db, allowed):
    baseline = REFERENCE(question, prior, db, allowed)
    if baseline is not None or not prior:
        return baseline
    q = question.strip().casefold()
    plural = re.match(r"^(?:(?:what do|do) they (?:say|mention|cover|discuss)|which of them)\b", q)
    singular = re.match(r"^(?:what does|does) it (?:say|mention|cover|discuss)\b", q)
    if plural or (singular and prior["total"] == 1):
        return [r["path"] for r in MATCH(db, prior["filters"], prior["within"], allowed)]
    return None


def output_doc_paths(result):
    return [d["path"] for d in result["documents"]]


def tool_checks(db, arm):
    matcher = {"literal-first": exact_literal_first, "resolve-folder-first": folder_resolved_first}
    context = patch.object(catalog_search, "matching_rows", matcher[arm]) if arm in matcher else nullcontext()
    rows, history = [], {}
    make_tool = snapshot_tool if arm == "snapshot-selection" else CATALOG
    with context:
        for c in CASES:
            prior = history.get(c["prior"])
            cap, args = c["cap"], c["args"]
            allowed, gold = selection(c["allowed"]), paths(c["gold"])
            answer, result = make_tool(db, allowed, cap, prior).invoke(args)
            # Re-run the identical structured input without truncation to score every path even
            # on count turns. Resolve from the same prior turn, before updating history.
            _, complete = make_tool(db, allowed, len(ROWS), prior).invoke(args)
            observed = output_doc_paths(complete)
            shown = output_doc_paths(result)
            expected_answer = str(len(gold)) if args["op"] == "count" else "\n".join(gold[:cap]) or "No matching files."
            if args["op"] == "list" and len(gold) > cap:
                expected_answer += f"\nShowing {cap} of {len(gold)} matching files."
            gold_visible = gold[:cap]
            expected_cards = [
                {"path": p, "filename": p.replace("\\", "/").rsplit("/", 1)[-1],
                 "language": (next(v[1] for v in ROWS.values() if v[0] == p) or "").lower().split("-")[0] or None}
                for p in gold_visible
            ]
            checks = dict(exact_paths=observed == gold, count=result["total"] == len(gold),
                          display=shown == gold_visible, cards=result["documents"] == expected_cards,
                          answer=answer == expected_answer)
            rows.append(dict(key=c["key"], split=c["split"], prompt=c["prompt"], prior=c["prior"],
                             args=args, allowed_paths=allowed, display_limit=cap, expected_paths=gold,
                             actual_paths=observed, expected_total=len(gold), actual_total=result["total"],
                             observed_filters=result["filters"], observed_within=result["within"],
                             shown=shown, answer=answer, checks=checks, passed=all(checks.values())))
            if "selected_paths" in result:
                rows[-1]["snapshot"] = result["selected_paths"]
            history[c["key"]] = result
    return rows, history


def ref_checks(db, history, resolver):
    results = []
    for c in REFS:
        allowed = selection(c["allowed"])
        previous = history[c["prior"]]
        model = FixedRouter()
        model.replies = [
            AIMessage(content="", tool_calls=[dict(name="vector_search", id="audit",
                                                  args={"query": "catalogprobe"})]),
            AIMessage(content="Fixture reader finished."),
        ]
        agent = AgentHandler(model, MarkerEmbedder(), db, limit=len(ROWS), max_keyword_queries=0)
        agent.source_paths = allowed
        # Seed the immediately preceding catalog turn with the actual production state.
        # No prose generator or router decides the fixed, deliberately non-discriminating query.
        agent.history = [HumanMessage(content="Previous catalog selection."),
                         AIMessage(content=str(previous["total"]), additional_kwargs={"catalog": previous})]
        context = (nullcontext() if resolver is REFERENCE else
                   patch("archive_app.agent_handler.referenced_catalog_paths", resolver))
        with context:
            agent.chat(c["prompt"])
        scope = resolver(c["prompt"], previous, db, allowed)
        effective = scope if scope is not None else allowed
        expected_scope = selection(c["gold"])
        expected_effective = expected_scope if expected_scope is not None else allowed
        expected_paths = paths(ALL) if expected_effective is None else expected_effective
        vector_paths = sorted(h["path"] for h in web_app.transcript(agent)[-1]["hits"])
        # The same marker is present in every file. Every file eligible for this FTS search
        # should match exactly once. An accidentally unscoped query becomes observable.
        hits = sorted(r["path"] for r in db.search("catalogprobe", len(ROWS), source_paths=effective))
        results.append(dict(key=c["key"], split=c["split"], prompt=c["prompt"], prior=c["prior"],
                            allowed_paths=allowed, expected_scope=expected_scope, actual_scope=scope,
                            expected_hits=expected_paths, actual_fts_hits=hits, actual_agent_vector_hits=vector_paths,
                            passed=scope == expected_scope and hits == expected_paths and vector_paths == expected_paths))
    return results


class MarkerEmbedder:
    def process_query(self, query):
        assert query == "catalogprobe"
        return [1.0] + [0.0] * (config.embedding_dimensions - 1)


class FixedRouter:
    """Substitute only model output. Every supplied tool argument is explicit in the trace."""
    def __init__(self):
        self.replies = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0)

    def catalog(self, **args):
        self.replies.append(AIMessage(content="", tool_calls=[
            dict(name="search_documents", id="audit", args=args)
        ]))


def http_checks(db, tmp):
    model = FixedRouter()
    client = web_app.app.test_client()
    rows = []

    def check(key, response, expected, *, ids=None):
        body = response.json
        actual_ids = None
        if ids is not None:
            docs = body if isinstance(body, list) else body.get("catalog", {}).get("documents", [])
            actual_ids = [d["path"] for d in docs]
        rows.append(dict(key=key, status=response.status_code, expected=expected, response=body,
                         expected_visible=selection(ids), actual_visible=actual_ids,
                         passed=response.status_code == expected and (ids is None or actual_ids == paths(ids))))

    def post(mode, query, args, **payload):
        model.catalog(**args)
        return client.post("/api/search", json=dict(mode=mode, query=query, **payload))

    with patch.object(web_app, "db", return_value=db), patch.object(web_app, "model", return_value=model), \
         patch.object(web_app, "embedder", return_value=None):
        client.get("/")
        check("ui-direct-path", client.get("/api/documents", query_string={"path": "Spanish/"}), 200, ids="acu")
        check("ui-direct-casefolded-path", client.get("/api/documents", query_string={"path": "spANish/"}), 200, ids="acu")
        check("ui-direct-impossible-date", client.get("/api/documents", query_string={"created_from": "2023-02-29"}), 400)
        check("bad-cap", client.post("/api/search", json=dict(mode="agent", query="List files.", max_documents=config.web_result_cap+1)), 400)
        resp = post("agent", "List PDFs.", dict(op="list", extension="pdf"),
                    max_documents=1, filters={"path": "Spanish/"})
        check("ui-capped-initial", resp, 200, ids="a")
        assert resp.json["catalog"]["total"] == 2
        continued = client.post("/api/conversation", json=dict(action="continue", search_id=resp.json["search_id"]))
        rows.append(dict(key="continue-visible-total", passed=continued.json[0]["catalog"] == resp.json["catalog"]))
        res = post("chat", "Of those, list the (3) versions.", dict(op="list", within_previous=True, filename="(3)"))
        check("continue-preserves-path-outside-cap", res, 200, ids="c")
        res = post("chat", "Start over and count all files.", dict(op="count"))
        check("fresh-in-active-ui-first-card", res, 200, ids="a")
        assert res.json["catalog"]["total"] == 3
        # A caller explicitly widening the UI constraint still refers to the old selected set.
        res = post("chat", "Of those, count the PDFs.", dict(op="count", extension="pdf", within_previous=True), filters={})
        check("explicit-ui-clear-first-card", res, 200, ids="a")
        rows[-1].update(expected_total=2, actual_total=res.json["catalog"]["total"])
        rows[-1]["passed"] &= res.json["catalog"]["total"] == 2
        res = post("agent", "Count all PDFs.", dict(op="count", extension="pdf"), max_documents=50, filters={})
        check("new-agent-fresh-full-search", res, 200, ids=PDF)
        res = post("agent", "Count all PDFs.", dict(op="count", extension="pdf"), filters={"path": "absent-shelf/"})
        check("empty-ui-intersection", res, 200, ids="")
        res = post("agent", "List files after Feb 31.", dict(op="list", created_from="2024-02-31"))
        check("invalid-catalog-date", res, 400)
        assert not model.replies

    # Saving then loading into a new AgentHandler tests persistence of the UI restriction.
    def stored(selection_paths):
        agent = AgentHandler(model, None, db, limit=50)
        agent.source_paths = selection_paths
        return agent

    original = stored(paths("acu"))
    model.catalog(op="list", extension="pdf")
    original.chat("List PDFs.")
    dest = Path(tmp) / "saved-chat.json"
    original.save(dest)
    loaded = stored(None)
    loaded.load(dest)
    model.catalog(op="count", within_previous=True)
    loaded.chat("Count those same files.")
    result = loaded.history[-1].additional_kwargs["catalog"]
    rows.append(dict(key="reload-prior-ui-scope", expected_paths=paths("ac"), actual_paths=output_doc_paths(result),
                     passed=output_doc_paths(result) == paths("ac")))
    for row in rows:
        row["split"] = {
            "explicit-ui-clear-first-card": "development",
            "reload-prior-ui-scope": "holdout",
        }.get(row["key"], "control")
    return rows


def tally(rows):
    return dict(passed=sum(row["passed"] for row in rows), total=len(rows),
                failures=[row["key"] for row in rows if not row["passed"]])


def paired(base, variant):
    changes = Counter()
    failures = []
    for a, b in zip(base, variant, strict=True):
        assert a["key"] == b["key"]
        changes[a["passed"], b["passed"]] += 1
        if a["passed"] != b["passed"]:
            failures.append({"key": a["key"], "split": a["split"], "before": a["passed"], "after": b["passed"]})
    return dict(both_correct=changes[True, True], fixed=changes[False, True], regressed=changes[True, False],
                both_wrong=changes[False, False], changes=failures)


def main():
    with tempfile.TemporaryDirectory(prefix="catalog-audit-") as tmp:
        db = build_db(Path(tmp) / "lance")
        baseline, history = tool_checks(db, "production")
        literal, _ = tool_checks(db, "literal-first")
        folder, _ = tool_checks(db, "resolve-folder-first")
        snapshots, _ = tool_checks(db, "snapshot-selection")
        refs = ref_checks(db, history, REFERENCE)
        pronouns = ref_checks(db, history, scope_pronoun)
        http = http_checks(db, tmp)
        with patch("archive_app.agent_handler.catalog_tool", snapshot_tool):
            snapshot_http = http_checks(db, tmp)
        comparisons = {"literal-first": paired(baseline, literal), "resolve-folder-first": paired(baseline, folder),
                       "pronoun-scope": paired(refs, pronouns), "snapshot-structured": paired(baseline, snapshots),
                       "snapshot-http-session": paired(http, snapshot_http)}
        # Targeted mutation of one field leaves the visible count identical and every path wrong.
        one = next(x for x in baseline if x["key"] == "spanish-language")
        other = next(x for x in baseline if x["key"] == "spanish-folder")
        equal_count_probe = dict(expected=one["actual_paths"], field_substituted=other["actual_paths"],
                                 count_would_pass=one["actual_total"] == other["actual_total"],
                                 exact_set_would_pass=one["actual_paths"] == other["actual_paths"])
        assert equal_count_probe["count_would_pass"] and not equal_count_probe["exact_set_would_pass"]
        # One argument bit distinguishes the already available replacement from an intersection.
        contrast = [next(r for r in baseline if r["key"] == k) for k in ("replace-explicit", "replace-intersection-probe")]
        result = dict(versions={"python": sys.version.split()[0], **{p: version(p) for p in ["lancedb","pyarrow","langchain-core","pydantic"]}},
                      documents=len(ROWS), checks={"structured": tally(baseline), "references": tally(refs), "http_and_session": tally(http)},
                      comparisons=comparisons, equal_count_probe=equal_count_probe, replacement_pair=contrast,
                      structured=baseline, references=refs, http_and_session=http,
                      experiments={"literal-first": literal, "resolve-folder-first": folder, "pronoun-scope": pronouns,
                                   "snapshot-structured": snapshots, "snapshot-http-session": snapshot_http})
    # Remove randomly generated Flask search IDs from saved evidence; preserve all search fields.
    for row in [*http, *snapshot_http]:
        if isinstance(row.get("response"), dict):
            row["response"].pop("search_id", None)
    target = OUT / "results.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"checks": result["checks"], "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
