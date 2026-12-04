"""Regression checks from the search quality audit. Run with python -m unittest search_quality_audit.test_search_quality."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage

from archive_app.agent_handler import AgentHandler
from archive_app.catalog_search import IncompleteCatalogSelection, matching_rows
from archive_app.archive_db import VectorHandler
from archive_app.grounded_answer import NO_EVIDENCE, verified_reply
from search_quality_audit.catalog.cases import CASES
from search_quality_audit.catalog.fixture import build_db, paths
from search_quality_audit.catalog.run import tool_checks
from search_quality_audit.web.probe import FixedEncoder
from web_app import app, transcript


class QuoteTests(unittest.TestCase):
    def test_copying_display_label_preserves_unique_verbatim_requirement(self):
        a = ("a", "c1", "Enter B-24.")
        for quote, claimed, sources, expected in [
            ("[c1] Enter B-24.", "c1", [a], "Enter B-24."),
            ("[c1] Enter B-24.", "c7", [a], None),
            ("[c7] Enter B-24.", "c7", [a], None),
            ("[c1] Enter B-25.", "c1", [a], None),
            ("[c1] Enter B-24.", "c1", [a, ("b", "c0", a[2])], None),
            ("[c1] ", "c1", [a], None),
            ("[c1] [c1] Enter B-24.", "c1", [a], None),
            ("[c7] text.", "c1", [("a", "c1", "Print [c7] text.")], "[c7] text."),
        ]:
            with self.subTest(quote=quote, claimed=claimed, sources=sources):
                raw = json.dumps(dict(quote=quote, chunk_id=claimed))
                reply = verified_reply(raw, sources)
                if expected is None:
                    self.assertEqual(reply.text, NO_EVIDENCE)
                else:
                    self.assertEqual(reply.text, f"{expected}\n\nSource: a (c1)")


class CatalogTests(unittest.TestCase):
    def test_catalog_filters_return_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, _ = tool_checks(build_db(Path(tmp)), "production")
        for row in rows:
            if row["split"] == "argument contrast":
                continue  # This diagnostic deliberately sends the wrong refinement flag.
            with self.subTest(query=row["prompt"]):
                self.assertEqual(row["actual_paths"], row["expected_paths"])
                self.assertTrue(row["passed"], row["checks"])

    def test_casefolded_names_and_folder_components(self):
        paths = ["ſpanish/note.txt", "es/report.ſs", "Spanish-ish/elsewhere.md"]
        with tempfile.TemporaryDirectory() as tmp:
            db = VectorHandler(tmp)
            db.write(
                [
                    dict(
                        path=path,
                        chunk_id="c0",
                        text="x",
                        embedding_text="x",
                        vector=FixedEncoder().process_query("x"),
                    )
                    for path in paths
                ]
            )
            for filters, scope, expected in [
                ({"exact_filename": "REPORT.SS"}, None, [paths[1]]),
                ({"folder": "Spanish", "filename": "report"}, None, []),
                ({"folder": "Spanish", "filename": "report"}, paths[1:], [paths[1]]),
            ]:
                with self.subTest(filters=filters, scope=scope):
                    rows = matching_rows(db, filters, [], scope)
                    self.assertEqual([row["path"] for row in rows], expected)

    def test_exact_filename_uses_spacing_from_the_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Mock()
            agent = AgentHandler(model, FixedEncoder(), build_db(Path(tmp)))
            for requested, model_name, expected in [
                (
                    "Harbor  - Audit (2).PDF",
                    "Harbor - Audit (2).PDF",
                    "Spanish/Harbor  - Audit (2).PDF",
                ),
                ("Report A - B.pdf", "Report A-B.pdf", "de/Report A - B.pdf"),
                ("Report A-B.pdf", "Report A - B.pdf", "German/Report A-B.pdf"),
            ]:
                with self.subTest(requested=requested):
                    model.bind_tools.return_value.invoke.return_value = AIMessage(
                        content="",
                        tool_calls=[
                            dict(
                                name="search_documents",
                                id="c",
                                args=dict(op="list", exact_filename=model_name),
                            )
                        ],
                    )
                    answer = agent.search(f'Locate the file called "{requested}".')
                    self.assertEqual(answer, expected)
                    self.assertEqual(
                        transcript(agent)[-1]["catalog"]["filters"]["exact_filename"], requested
                    )


@unittest.skipUnless(os.getenv("ARCHIVE_LIVE_TESTS") == "1", "requires the local chat model")
class LiveCatalogTests(unittest.TestCase):
    def test_agent_returns_expected_metadata_files(self):
        cases = {case["key"]: case for case in CASES}
        keys = (
            "exact-conflict-dev",
            "exact-conflict-held",
            "exact-spacing-control",
            "duplicate",
            "folder-bridge-dev",
            "folder-french-held",
            "folder-german-held",
        )
        with tempfile.TemporaryDirectory() as tmp, patch(
            "web_app.db", return_value=build_db(Path(tmp))
        ):
            for key in keys:
                case = cases[key]
                with self.subTest(query=case["prompt"]), app.test_client() as client:
                    client.get("/")
                    response = client.post(
                        "/api/search",
                        json=dict(
                            mode="agent",
                            query=case["prompt"],
                            max_documents=50,
                        ),
                    )
                    self.assertEqual(response.status_code, 200, response.json)
                    self.assertIn("catalog", response.json)
                    catalog = response.json["catalog"]
                    expected = paths(case["gold"])
                    self.assertEqual(catalog["op"], case["args"]["op"])
                    self.assertEqual(catalog["total"], len(expected))
                    self.assertEqual([d["path"] for d in catalog["documents"]], expected)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.db = VectorHandler(self.tmp)
        self.files = {
            "a/urls.md": "pl",
            "b/urls.md": "pl",
            "c/urls.md": "uk",
            "outside/urls.md": "uk",
            "a/other.txt": "uk",
        }
        self.db.write(
            [
                dict(
                    path=path,
                    chunk_id="c0",
                    text="installation",
                    embedding_text="installation",
                    vector=FixedEncoder().process_query("installation"),
                    metadata={"language": lang},
                )
                for path, lang in self.files.items()
            ]
        )
        self.model = Mock()
        self.agent = AgentHandler(
            self.model, FixedEncoder(), self.db, limit=1, passage_mode="merged"
        )
        self.agent.source_paths = [p for p in self.files if not p.startswith("outside/")]

    def catalog(self, q, **args):
        self.model.bind_tools.return_value.invoke.return_value = AIMessage(
            content="", tool_calls=[dict(name="search_documents", id="catalog", args=args)]
        )
        self.agent.chat(q)
        return transcript(self.agent)[-1]["catalog"]

    def urls(self):
        return self.catalog(
            "List Polish files with urls in the name.", op="list", language="pl", filename="urls"
        )

    def content(self, q):
        self.model.bind_tools.return_value.invoke.return_value = AIMessage(
            content="",
            tool_calls=[dict(name="vector_search", id="v", args={"query": "installation"})],
        )
        self.model.invoke.return_value = AIMessage(content="null")
        self.agent.chat(q)
        return self.agent.scope.get("source_paths")

    def test_hidden_members_persist_for_vector_and_fts_across_content_and_reload(self):
        cat = self.urls()
        self.assertEqual((cat["total"], len(cat["documents"])), (2, 1))
        expected = {"a/urls.md", "b/urls.md"}
        self.agent.source_paths = None
        with patch.object(self.db, "search", wraps=self.db.search) as search:
            for question in (
                "What do those files say?",
                "According to that selection, what is required?",
            ):
                self.assertEqual(set(self.content(question)), expected)
                self.assertTrue(any(isinstance(c.args[0], str) for c in search.call_args_list))
                self.assertTrue(any(not isinstance(c.args[0], str) for c in search.call_args_list))
                self.assertTrue(
                    all(set(c.kwargs["source_paths"]) == expected for c in search.call_args_list)
                )
                search.reset_mock()
                history = Path(self.tmp) / "history.json"
                self.agent.save(history)
                self.agent = AgentHandler(
                    self.model, FixedEncoder(), self.db, limit=1, passage_mode="merged"
                )
                self.agent.load(history)
        self.assertIsNone(self.content('Across the archive, find the words "those files".'))
        self.assertIsNone(self.content("What do those files say?"))

    def test_replacement_keeps_other_predicates_and_the_original_ui_scope(self):
        self.urls()
        self.agent.source_paths = None
        switched = self.catalog(
            "Switch to Ukrainian instead.", op="list", language="uk", within_previous=True
        )
        self.assertEqual((switched["total"], switched["documents"][0]["path"]), (1, "c/urls.md"))
        count = self.catalog(
            "Across the whole archive, count Markdown files.",
            op="count",
            extension="md",
            within_previous=True,
        )
        self.assertEqual(count["total"], 4)

    def test_of_those_intersects_current_ui_with_saved_membership_even_if_router_omits_flag(self):
        self.urls()
        self.agent.source_paths = ["outside/urls.md", "b/urls.md"]
        refined = self.catalog("Of those, count the Markdown files.", op="count", extension="md")
        self.assertEqual([doc["path"] for doc in refined["documents"]], ["b/urls.md"])
        self.assertEqual(refined["total"], 1)

    def test_empty_selection_stays_empty_and_does_not_enter_model_or_ui_as_a_file_list(self):
        self.catalog("List missing files.", op="list", filename="missing")
        self.assertEqual(self.content("Of those, which mention installation?"), [])
        self.assertEqual(transcript(self.agent)[-1]["hits"], [])
        self.assertEqual(self.content("Which of them mention installation?"), [])

    def test_content_question_with_switch_in_the_passage_topic(self):
        self.urls()
        self.assertEqual(
            set(self.content("What do those files say about when to switch to backup?")),
            {"a/urls.md", "b/urls.md"},
        )

    def test_legacy_complete_and_empty_catalogs_use_the_saved_references(self):
        for saved in ([], [{"path": "a/urls.md"}]):
            with self.subTest(saved=saved):
                self.agent.history = [
                    HumanMessage(content="List Polish files."),
                    AIMessage(
                        content="List",
                        additional_kwargs={
                            "catalog": dict(
                                filters={"language": "pl"},
                                within=[],
                                op="list",
                                total=len(saved),
                                documents=saved,
                            )
                        },
                    ),
                ]
                self.assertEqual(
                    self.content("What do those files say?"), [d["path"] for d in saved]
                )

    def test_explicit_selected_content_cannot_be_answered_with_a_catalog_list(self):
        self.urls()
        self.model.bind_tools.return_value.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                dict(name="search_documents", id="c", args={"op": "list", "filename": "urls.md"})
            ],
        )
        self.model.invoke.return_value = AIMessage(content="null")
        self.agent.chat("What do those files say about installation?")
        turn = transcript(self.agent)[-1]
        self.assertEqual(turn["search_tools"][0], "vector_search")
        self.assertNotIn("catalog", turn)

    def test_fresh_query_can_execute_wrapped_json_without_previous_files(self):
        self.urls()
        self.model.bind_tools.return_value.invoke.return_value = AIMessage(
            content='{"name":"search_documents","arguments":{"op":"count","extension":"md"}}\n</tool_call>'
        )
        self.agent.chat("Start over and count Markdown files.")
        self.assertEqual(transcript(self.agent)[-1]["answer"], "3")

    def test_named_metadata_fields_can_still_be_refined(self):
        self.urls()
        result = self.catalog("Which of those filenames mention urls?", op="list", filename="urls")
        self.assertEqual(result["total"], 2)

    def test_incomplete_legacy_scope_cannot_expand_on_refinement_or_replacement(self):
        self.urls()
        old = self.agent.history[-1].additional_kwargs
        del old["catalog_scope"]
        with self.assertRaises(IncompleteCatalogSelection):
            self.content("Of those, which mention installation?")
        old["catalog"]["total"] = len(old["catalog"]["documents"])
        self.catalog("Of those, count the Markdown files.", op="count", extension="md")
        with self.assertRaises(IncompleteCatalogSelection):
            self.catalog("Switch to Ukrainian instead.", op="list", language="uk")

    def test_saved_full_membership_stays_out_of_public_and_prompt_catalog(self):
        result = self.urls()
        history = self.agent.history
        self.assertNotIn("selected_paths", result)
        self.assertNotIn("outer_paths", result)
        tool_payload = json.loads(history[-2].content)
        self.assertEqual(result, tool_payload)
        self.assertNotIn("b/urls.md", history[-2].content)
        self.assertNotIn("c/urls.md", history[-2].content)
        self.assertIn("b/urls.md", history[-1].additional_kwargs["catalog_scope"]["selected_paths"])

    def test_references_to_listed_files_do_not_force_a_passage_lookup(self):
        for q in (
            "List those files you mentioned.",
            "According to that selection, which are PDFs?",
            "Which of those files mention 'tax' in their names?",
        ):
            with self.subTest(q=q):
                self.urls()
                self.assertIn("documents", self.catalog(q, op="list"))

    def test_start_over_in_a_passage_topic_keeps_its_selection(self):
        self.urls()
        self.assertEqual(
            set(self.content("What do those files say about how to start over?")),
            {"a/urls.md", "b/urls.md"},
        )

    def test_ranked_keyword_only_followup_keeps_selection_for_the_next_turn(self):
        self.urls()
        self.agent.passage_mode = "ranked"
        search = self.db.search

        def only_keywords(query, *args, **kwargs):
            return search(query, *args, **kwargs) if isinstance(query, str) else []

        with patch.object(self.db, "search", side_effect=only_keywords):
            for _ in range(2):
                self.assertEqual(
                    set(self.content("What do those files say about installation?")),
                    {"a/urls.md", "b/urls.md"},
                )
                self.assertEqual(
                    transcript(self.agent)[-1]["search_tools"], ["vector_search", "keyword_search"]
                )
