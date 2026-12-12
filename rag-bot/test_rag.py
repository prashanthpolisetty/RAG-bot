import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from grounding import REFUSAL, STARTERS, sample_files, parse_answer
from query import ask_question
from utils.ingestion import process_directory


class DocumentTests(unittest.TestCase):
    def test_extract_and_replace(self):
        import fitz
        from docx import Document

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with fitz.open() as pdf:
                for text in ("Blue Dock", "Inventory NX-5193"):
                    pdf.new_page().insert_text((50, 50), text)
                pdf.save(str(root / "a.pdf"))
            doc = Document()
            doc.add_table(rows=1, cols=1).cell(0, 0).text = "Cedar Pier"
            doc.save(root / "b.docx")
            note = root / "c.txt"
            note.write_text("Original")
            self.assertEqual(list(process_directory(folder)), [
                ("a.pdf", 1, "Blue Dock"), ("a.pdf", 2, "Inventory NX-5193"),
                ("b.docx", None, "Cedar Pier"), ("c.txt", None, "Original")])
            note.write_text("Replacement")
            self.assertEqual(list(process_directory(folder))[-1][-1], "Replacement")

    def test_unsupported_citations(self):
        evidence = [("62 sensors", {"source": "a.pdf"})]
        for refs in ([], [{"id": 0, "quote": "62"}], [{"id": 2, "quote": "62"}],
                     [{"id": 1, "quote": "92"}], [{"id": 1, "quote": ""}]):
            raw = json.dumps({"answer": "92", "citations": refs})
            self.assertEqual(parse_answer(raw, evidence), (REFUSAL, []))

    @patch("query.call_gemini")
    def test_only_cited_page(self, generate):
        db = Mock()
        db.similarity_search.return_value = [
            Mock(page_content="37 sensors", metadata={"source": "a.txt"}),
            Mock(page_content="62 sensors", metadata={"source": "b.pdf", "page": 2})]
        generate.return_value = '{"answer":"62","citations":[{"id":2,"quote":"62 sensors"}]}'
        self.assertEqual(ask_question("How many?", db),
                         ("62", [{"source": "b.pdf", "page": 2, "content": "62 sensors"}]))
        generate.assert_called_once()

    @patch("query.call_gemini")
    def test_missing_fact_and_invalid_response(self, generate):
        db = Mock()
        db.similarity_search.return_value = [Mock(page_content="Cedar", metadata={"source":"a"})]
        generate.return_value = '{"answer":null,"citations":[]}'
        self.assertEqual(ask_question("Budget?", db), (REFUSAL, []))
        generate.return_value = "invalid"
        self.assertEqual(ask_question("Budget?", db)[1], [])

    def test_overview_coverage(self):
        db = Mock()
        meta = [{"source": name, "chunk": i} for name in ("a", "b") for i in range(10)]
        db.get.side_effect = [{"ids": list(range(20)), "metadatas": meta},
                              {"documents": [], "metadatas": []}]
        self.assertTrue(sample_files(db, 4)[1])
        self.assertEqual(db.get.call_args.kwargs["ids"], [0, 9, 10, 19])
        self.assertEqual(len(STARTERS), 3)


class InterfaceTests(unittest.TestCase):
    def test_starters_and_clear(self):
        import os
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-only"}):
            ui = AppTest.from_file("app.py").run()
            self.assertFalse(ui.exception)
            self.assertTrue(ui.chat_input[0].disabled)
            self.assertTrue(ui.button[0].disabled)
            self.assertFalse(set(STARTERS).intersection(b.label for b in ui.button))
            current = Mock(files=["notes.txt"], answers={})
            ui.session_state["current"] = current
            ui.run()
            self.assertFalse(ui.chat_input[0].disabled)
            for label, question in STARTERS.items():
                with patch("query.ask_question", return_value=("Example", [])) as ask:
                    next(b for b in ui.button if b.label == label).click().run()
                    self.assertFalse(ui.exception)
                    ask.assert_called_once_with(question, current.db)
                    next(b for b in ui.button if b.label == "Clear Chat History").click().run()
                    self.assertFalse(ui.session_state["messages"])


class IndexTests(unittest.TestCase):
    def test_private_collections(self):
        from index import build_vector_store

        embeddings = Mock()
        embeddings.embed_documents.side_effect = lambda texts: [[1., 0.] for _ in texts]
        embeddings.embed_query.return_value = [1., 0.]
        with tempfile.TemporaryDirectory() as root, patch("index.get_embeddings", return_value=embeddings):
            path = Path(root, "notes.txt")
            stores = []
            for note in ["Alpha", "Bravo"]:
                path.write_text(note)
                store = build_vector_store(root, session=True)
                self.addCleanup(store.delete_collection)
                stores.append(store)
            for store, note in zip(stores, ["Alpha", "Bravo"]):
                docs = store.similarity_search("notes", k=1)
                self.assertEqual([d.page_content for d in docs], [note])
                self.assertEqual(sample_files(store)[0][0][0], note)
