"""Auto-verifications du projet (stdlib unittest, sans dependance de test)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import LLMConfig, generate_answer  # noqa: E402
from ingest import DocumentChunk, extract_chunks  # noqa: E402
from rag import Hit, RagIndex  # noqa: E402


def make_pdf(text: str) -> bytes:
    """Construit un PDF 1 page minimal contenant `text`."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


class _MockLLMHandler(BaseHTTPRequestHandler):
    """Faux serveur compatible OpenAI (vLLM) pour les tests."""

    calls: list = []
    model_id = "meta-llama/Llama-3.1-8B-Instruct"

    def log_message(self, *args):  # pragma: no cover - silencieux
        pass

    def _json(self, obj, status=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self._json({"data": [{"id": self.model_id}]})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).calls.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "body": body}
        )
        if self.path == "/v1/chat/completions":
            self._json({"choices": [{"message": {"content": "Réponse rédigée par le modèle Meta."}}]})
        else:
            self.send_error(404)


class IngestTest(unittest.TestCase):
    def test_extract_chunks_source_and_page(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
            fh.write(make_pdf("Le conge de maternite est de quatorze semaines."))
            path = fh.name
        try:
            chunks = extract_chunks(path, source="code_travail.pdf")
        finally:
            os.unlink(path)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].source, "code_travail.pdf")
        self.assertEqual(chunks[0].page, 1)
        self.assertIn("maternite", chunks[0].text)


class RagTest(unittest.TestCase):
    def test_search_returns_relevant_chunk_and_handles_empty(self):
        index = RagIndex()
        self.assertEqual(index.search("maternite"), [])
        index.add([
            DocumentChunk("code_travail.pdf", 1, "Le conge de maternite est de quatorze semaines."),
            DocumentChunk("constitution.pdf", 3, "Le president de la republique est elu pour cinq ans."),
        ])
        hits = index.search("duree du conge de maternite", k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.source, "code_travail.pdf")


class AgentTest(unittest.TestCase):
    def test_extractive_answer_without_llm(self):
        for key in ("API_KEY", "OPENAI_API_KEY", "MODEL", "JURIDIQUE_LLM_MODEL"):
            os.environ.pop(key, None)
        chunk = DocumentChunk("code_travail.pdf", 7, "Le conge de maternite est de quatorze semaines.")
        answer = generate_answer("conge maternite", [Hit(chunk, 0.9)])
        self.assertEqual(answer.sources[0].chunk.source, "code_travail.pdf")
        self.assertIn("quatorze semaines", answer.text)
        self.assertIn("extractive", answer.text.lower())
        self.assertIsNone(answer.error)
        self.assertIn("aucun extrait", generate_answer("x", []).text.lower())


class LLMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_chat_completion_openai_compatible(self):
        chunk = DocumentChunk("code_travail.pdf", 7, "Le conge de maternite est de quatorze semaines.")
        answer = generate_answer(
            "conge maternite",
            [Hit(chunk, 0.9)],
            llm=LLMConfig(base_url=self.base_url, api_key="test-key"),
        )
        self.assertEqual(answer.text, "Réponse rédigée par le modèle Meta.")
        self.assertEqual(answer.model, _MockLLMHandler.model_id)
        self.assertIsNone(answer.error)
        self.assertEqual(answer.sources[0].chunk.source, "code_travail.pdf")
        call = _MockLLMHandler.calls[-1]
        self.assertEqual(call["path"], "/v1/chat/completions")
        self.assertEqual(call["auth"], "Bearer test-key")
        self.assertEqual(call["body"]["model"], _MockLLMHandler.model_id)
        self.assertEqual([m["role"] for m in call["body"]["messages"]], ["system", "user"])

    def test_llm_error_falls_back_to_extractive(self):
        chunk = DocumentChunk("code_travail.pdf", 7, "Le conge de maternite est de quatorze semaines.")
        answer = generate_answer(
            "conge maternite",
            [Hit(chunk, 0.9)],
            llm=LLMConfig(base_url=self.base_url + "/mauvais", api_key="test-key", timeout=5),
        )
        self.assertIsNotNone(answer.error)
        self.assertIn("HTTP 404", answer.error)
        self.assertIn("extractive", answer.text.lower())
        self.assertIn("quatorze semaines", answer.text)


class StreamlitAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_interface_index_and_answer_with_meta_llm(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "textes").mkdir()
            (tmp_path / "textes" / "code_travail.pdf").write_bytes(
                make_pdf("Le conge de maternite est de quatorze semaines.")
            )
            shutil.copytree(ROOT / "assets", tmp_path / "assets")
            shutil.copy(ROOT / "app.py", tmp_path / "app.py")

            at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60).run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Assistant juridique" in m.value for m in at.markdown))
            self.assertTrue(any("Aucun document indexé" in w.value for w in at.warning))

            index_btn = next(b for b in at.button if b.label == "Indexer le dossier textes/")
            index_btn.click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Index prêt" in s.value for s in at.success))

            api_key_input = next(t for t in at.text_input if t.label == "API_KEY")
            api_key_input.set_value("test-key").run()
            base_url_input = next(t for t in at.text_input if t.label == "BASE_URL")
            base_url_input.set_value(self.base_url).run()

            at.text_area[0].set_value("congé de maternité")
            answer_btn = next(b for b in at.button if b.label == "Répondre")
            self.assertFalse(answer_btn.disabled)
            answer_btn.click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Réponse rédigée par le modèle Meta." in m.value for m in at.markdown))
            self.assertTrue(any("Généré par meta-llama/Llama-3.1-8B-Instruct" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
