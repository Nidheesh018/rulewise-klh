import unittest
from unittest.mock import patch
from citation_validator import validate
from evaluate import run
from hybrid_retriever import Search
from pdf_processor import PDF, extract
from rag_engine import answer


class RulewiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = Search(extract(PDF.read_bytes()))

    def test_regulations(self):
        for result in run(self.search):
            with self.subTest(question=result["question"]):
                self.assertTrue(
                    all(result[key] for key in ("retrieval", "coverage", "citations"))
                )

    def test_reject_invalid_claims(self):
        rows = [(11, "Attendance", "Minimum attendance 85%. Other figure 10%.")]
        claim = dict(source=0, text="Minimum 85%", quote="Minimum attendance 85%.")
        self.assertEqual(validate([claim], rows), [claim])
        for changes in (
            dict(source=-1),
            dict(text="Minimum 10%"),
            dict(quote=None),
            dict(quote="Invented quotation"),
        ):
            with self.assertRaises(ValueError):
                validate([claim | changes], rows)

    @patch("rag_engine.generate", side_effect=ValueError("Invalid response"))
    def test_local_fallback(self, generate):
        items, _, mode = answer("minimum attendance", self.search, True)
        self.assertTrue(items)
        self.assertIn("Local excerpts", mode)


class ProviderTests(unittest.TestCase):
    @patch("rag_engine.requests.post")
    def test_provider_routing(self, post):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from rag_engine import generate, read_config

        post.return_value.json.return_value = {
            "choices": [{"message": {"content": '{"claims":[]}'}}]
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            for name, host in [
                ("GROQ", "api.groq.com"),
                ("GEMINI", "generativelanguage.googleapis.com"),
            ]:
                path.write_text(f"{name}_API_KEY=dummy")
                generate("question", [], read_config(path))
                self.assertTrue(post.call_args.args[0].startswith(f"https://{host}/"))
                self.assertEqual(
                    post.call_args.kwargs["headers"]["Authorization"], "Bearer dummy"
                )
            for contents in ("", "RULEWISE_PROVIDER=local\nGROQ_API_KEY=a"):
                path.write_text(contents)
                self.assertIsNone(read_config(path))


class PortalTests(unittest.TestCase):
    def test_new_questions(self):
        search = Search(extract(PDF.read_bytes()))
        for question in [
            "Where is the nearest university hospital?",
            "How much is the condonation fee?",
            "What is the campus bus schedule?",
            "What's the cafeteria menu today?",
        ]:
            with self.subTest(question=question):
                self.assertFalse(answer(question, search)[0])
        items, rows, _ = answer("Can I get attendance condonation in summer?", search)
        self.assertIn("not available in the summer", items[0]["text"])
        self.assertEqual(rows[items[0]["source"]][0], 6)

    @patch("rag_engine.read_config", return_value=None)
    def test_ui(self, config):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py").run(timeout=12)
        self.assertFalse(app.exception)
        self.assertEqual(
            len([b for b in app.button if (b.key or "").startswith("sample_")]), 10
        )
        app.button(key="sample_0").click().run()
        self.assertTrue(app.session_state["history"])
        self.assertFalse(app.exception)
        app.radio[0].set_value("Document library").run()
        app.text_input[0].set_value("condonation").run()
        self.assertIn("11", app.selectbox[0].options)
        app.radio[0].set_value("Evaluation").run()
        next(b for b in app.button if b.label == "Run 14 checks").click().run()
        self.assertEqual(len(app.session_state["results"]), 14)
        self.assertFalse(app.exception)
