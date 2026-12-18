"""Auto-verifications du projet (stdlib unittest, sans dependance de test)."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import generate_answer  # noqa: E402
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
        os.environ.pop("JURIDIQUE_LLM_MODEL", None)
        chunk = DocumentChunk("code_travail.pdf", 7, "Le conge de maternite est de quatorze semaines.")
        answer = generate_answer("conge maternite", [Hit(chunk, 0.9)])
        self.assertEqual(answer.sources[0].chunk.source, "code_travail.pdf")
        self.assertIn("quatorze semaines", answer.text)
        self.assertIn("extractive", answer.text.lower())
        self.assertIn("aucun extrait", generate_answer("x", []).text.lower())


class StreamlitAppTest(unittest.TestCase):
    def test_interface_index_and_answer(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "textes").mkdir()
            (tmp_path / "textes" / "code_travail.pdf").write_bytes(
                make_pdf("Le conge de maternite est de quatorze semaines.")
            )
            shutil.copy(ROOT / "app.py", tmp_path / "app.py")

            at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60).run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Assistant juridique local" in t.value for t in at.title))
            self.assertTrue(any("Aucun document indexé" in w.value for w in at.warning))

            index_btn = next(b for b in at.button if b.label == "Indexer le dossier textes/")
            index_btn.click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Index prêt" in s.value for s in at.success))

            at.text_area[0].set_value("congé de maternité").run()
            answer_btn = next(b for b in at.button if b.label == "Répondre")
            self.assertFalse(answer_btn.disabled)
            answer_btn.click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("quatorze semaines" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
