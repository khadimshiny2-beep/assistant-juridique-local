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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag  # noqa: E402
from agent import LLMConfig, charger_dotenv, chat_completion, list_models  # noqa: E402
from ingest import extract_chunks, extract_text  # noqa: E402

ENV_NEUTRE = {
    "API_KEY": "",
    "OPENAI_API_KEY": "",
    "MODEL": "",
    "JURIDIQUE_LLM_MODEL": "",
    "BASE_URL": "",
    "SEUIL": "",
    "SEUIL_LEXICAL": "",
    "JURIDIQUE_EMBEDDING": "lexical",
}


def make_pdf(text: str) -> bytes:
    """Construit un PDF 1 page minimal contenant `text` (une ligne par `\\n`, latin-1)."""
    lignes = text.split("\n")
    stream = "\n".join(
        f"BT /F1 12 Tf 72 {720 - 16 * i} Td ({ligne}) Tj ET" for i, ligne in enumerate(lignes)
    ).encode("latin-1")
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


PDF_FAMILLE = make_pdf(
    "Article 111 Sexe et age Le mariage ne peut etre contracte qu'entre un homme age de plus "
    "de 18 ans et une femme agee de plus de 16 ans sauf dispense d'age.\n"
    "Article 147 Declaration tardive du mariage Dans les six mois de la conclusion du mariage, "
    "les epoux doivent se presenter devant l'officier de l'etat civil."
)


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
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "user_agent": self.headers.get("User-Agent"),
                "body": body,
            }
        )
        if self.path == "/v1/chat/completions":
            self._json({"choices": [{"message": {"content": "Réponse rédigée par le modèle Meta."}}]})
        else:
            self.send_error(404)


class _MockLLMServer(unittest.TestCase):
    """Base : un faux serveur OpenAI local par classe de test."""

    @classmethod
    def setUpClass(cls):
        _MockLLMHandler.calls.clear()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()


def _preparer_dossier(tmp: Path) -> None:
    (tmp / "textes").mkdir()
    (tmp / "textes" / "code_famille_2001.pdf").write_bytes(PDF_FAMILLE)


class IngestTest(unittest.TestCase):
    def test_extract_text_and_chunks_source_and_page(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
            fh.write(make_pdf("Le conge de maternite est de quatorze semaines."))
            path = fh.name
        try:
            self.assertIn("quatorze semaines", extract_text(path))
            chunks = extract_chunks(path, source="code_travail.pdf")
        finally:
            os.unlink(path)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].source, "code_travail.pdf")
        self.assertEqual(chunks[0].page, 1)
        self.assertIn("maternite", chunks[0].text)


class RagTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        _preparer_dossier(self.tmp)
        self._env = mock.patch.dict(os.environ, ENV_NEUTRE)
        self._env.start()
        rag.configurer_racine(self.tmp)

    def tearDown(self):
        self._env.stop()
        rag.configurer_racine(ROOT)
        self._tmp.cleanup()

    def test_index_recherche_article_et_refus(self):
        self.assertIsNone(rag.infos_index())
        corpus = rag.construire_index(verbeux=False)
        self.assertEqual(rag.infos_index(), (len(corpus), 1))
        self.assertTrue(rag.FICHIER_INDEX.exists() and rag.FICHIER_META.exists())

        extraits = rag.rechercher("Quel est l'age minimum pour le mariage ?")
        self.assertTrue(extraits)
        self.assertEqual(extraits[0]["article"], "Article 111")
        self.assertEqual(extraits[0]["titre"], "code famille 2001")
        self.assertEqual(extraits[0]["date"], "2001")

        exact = rag.rechercher("Que dit l'article 147 du Code de la famille ?")
        self.assertEqual([e["article"] for e in exact], ["Article 147"])
        self.assertEqual(rag.rechercher("Que dit l'article 999 du Code de la famille ?"), [])

        refus = rag.repondre("Quel est le prix du riz au Senegal ?")
        self.assertEqual(refus.statut, "refus")
        self.assertIn("Je ne trouve pas", refus.texte)
        self.assertEqual(refus.extraits, [])

        sans_cle = rag.repondre("Quel est l'age minimum pour le mariage ?")
        self.assertEqual(sans_cle.statut, "extraits_seuls")
        self.assertIsNone(sans_cle.erreur)
        self.assertEqual(sans_cle.extraits[0]["article"], "Article 111")
        self.assertIn("Aucun modèle", sans_cle.texte)

        rag.supprimer_index()
        self.assertIsNone(rag.infos_index())


class DotenvTest(unittest.TestCase):
    def test_charge_dotenv_sans_ecraser_et_alimente_llmconfig(self):
        with tempfile.TemporaryDirectory() as tmp:
            fichier = Path(tmp) / ".env"
            fichier.write_text(
                "# commentaire\nBASE_URL=\"https://exemple.test/v1\"\n"
                "API_KEY=cle-du-fichier\nexport MODEL=mon-modele\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"API_KEY": "deja-definie"}, clear=True):
                charger_dotenv(fichier)
                self.assertEqual(os.environ["BASE_URL"], "https://exemple.test/v1")
                self.assertEqual(os.environ["API_KEY"], "deja-definie")
                self.assertEqual(os.environ["MODEL"], "mon-modele")
                config = LLMConfig.from_env()
                self.assertTrue(config.configured)
                self.assertEqual(config.base_url, "https://exemple.test/v1")
                self.assertEqual(config.api_key, "deja-definie")
                self.assertEqual(config.model, "mon-modele")


class SSLTest(unittest.TestCase):
    def test_contexte_tls_charge_un_bundle_ca(self):
        from agent import _ssl_context

        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": ""}):
            ctx = _ssl_context()
        self.assertGreater(ctx.cert_store_stats()["x509_ca"], 0)


class LLMTest(_MockLLMServer):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        _preparer_dossier(self.tmp)
        self._env = mock.patch.dict(os.environ, ENV_NEUTRE)
        self._env.start()
        rag.configurer_racine(self.tmp)
        rag.construire_index(verbeux=False)
        _MockLLMHandler.calls.clear()

    def tearDown(self):
        self._env.stop()
        rag.configurer_racine(ROOT)
        self._tmp.cleanup()

    def test_chat_completion_openai_compatible(self):
        config = LLMConfig(base_url=self.base_url, api_key="test-key")
        self.assertEqual(list_models(config), [_MockLLMHandler.model_id])
        texte, modele = chat_completion(
            config,
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
            temperature=0.0,
        )
        self.assertEqual(texte, "Réponse rédigée par le modèle Meta.")
        self.assertEqual(modele, _MockLLMHandler.model_id)
        call = _MockLLMHandler.calls[-1]
        self.assertEqual(call["path"], "/v1/chat/completions")
        self.assertEqual(call["auth"], "Bearer test-key")
        self.assertEqual(call["user_agent"], "assistant-juridique-local/1.0")
        self.assertEqual(call["body"]["model"], _MockLLMHandler.model_id)
        self.assertEqual(call["body"]["temperature"], 0.0)
        self.assertEqual([m["role"] for m in call["body"]["messages"]], ["system", "user"])

    def test_repondre_avec_modele_meta(self):
        config = LLMConfig(base_url=self.base_url, api_key="test-key")
        reponse = rag.repondre("Quel est l'age minimum pour le mariage ?", llm=config)
        self.assertEqual(reponse.statut, "ok")
        self.assertEqual(reponse.texte, "Réponse rédigée par le modèle Meta.")
        self.assertEqual(reponse.modele, _MockLLMHandler.model_id)
        self.assertIsNone(reponse.erreur)
        self.assertEqual(reponse.extraits[0]["article"], "Article 111")
        call = _MockLLMHandler.calls[-1]
        self.assertEqual(call["body"]["messages"][0]["role"], "system")
        self.assertIn("Article 111", call["body"]["messages"][1]["content"])
        self.assertIn("age minimum", call["body"]["messages"][1]["content"])

    def test_erreur_modele_bascule_en_extraits_seuls(self):
        config = LLMConfig(base_url=self.base_url + "/mauvais", api_key="test-key", timeout=5)
        reponse = rag.repondre("Quel est l'age minimum pour le mariage ?", llm=config)
        self.assertEqual(reponse.statut, "extraits_seuls")
        self.assertIsNotNone(reponse.erreur)
        self.assertIn("HTTP 404", reponse.erreur)
        self.assertEqual(reponse.extraits[0]["article"], "Article 111")
        self.assertIn("Serveur de génération indisponible", reponse.texte)


class StreamlitAppTest(_MockLLMServer):
    def test_interface_sans_sidebar_repond_et_montre_les_documents_groupe4(self):
        from streamlit.testing.v1 import AppTest

        env = {**ENV_NEUTRE, "API_KEY": "test-key", "BASE_URL": self.base_url}
        with mock.patch.dict(os.environ, env), tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _preparer_dossier(tmp_path)
            shutil.copytree(ROOT / "assets", tmp_path / "assets")
            shutil.copy(ROOT / "assistant_juridique_groupe4.ipynb", tmp_path)
            shutil.copy(ROOT / "SunuDroit_presentation.pptx", tmp_path)
            shutil.copy(ROOT / "app.py", tmp_path / "app.py")
            rag.configurer_racine(tmp_path)
            _MockLLMHandler.calls.clear()
            try:
                at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60).run()
                self.assertFalse(at.exception)
                # Les sections « Préparer les documents » et « Modèle Meta » ont disparu
                self.assertFalse(any(b.label.startswith("Indexer") for b in at.button))
                self.assertFalse(any(t.label in ("API_KEY", "BASE_URL") for t in at.text_input))
                self.assertTrue(any("Assistant juridique" in m.value for m in at.markdown))
                self.assertTrue(any("Index absent" in w.value for w in at.warning))
                self.assertTrue(next(b for b in at.button if b.label == "Répondre").disabled)

                # Une fois l'index construit (CLI rag.py), on peut répondre avec la config .env
                rag.construire_index(verbeux=False)
                at.run()
                self.assertFalse(at.exception)
                self.assertFalse(any("Index absent" in w.value for w in at.warning))
                self.assertFalse(next(b for b in at.button if b.label == "Répondre").disabled)
                self.assertTrue(any("Meta Llama configuré" in m.value for m in at.markdown))

                # Notebook et présentation intégrés dans les onglets + téléchargements
                self.assertEqual(len(at.get("download_button")), 2)
                cartes = [m.value for m in at.markdown if m.value.startswith('<div class="slide-card">')]
                self.assertEqual(len(cartes), 10)
                self.assertTrue(any("Diapositive 10 / 10" in v for v in cartes))
                self.assertTrue(any("Daouda KA" in m.value for m in at.markdown))

                at.text_area[0].set_value("Quel est l'âge minimum pour le mariage ?")
                next(b for b in at.button if b.label == "Répondre").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any("Réponse rédigée par le modèle Meta." in m.value for m in at.markdown))
                self.assertTrue(any("Généré par meta-llama/Llama-3.1-8B-Instruct" in m.value for m in at.markdown))
                self.assertTrue(any("Article 111" in c.value for c in at.caption))
                self.assertEqual(len(_MockLLMHandler.calls), 1)
                self.assertEqual(_MockLLMHandler.calls[0]["auth"], "Bearer test-key")

                at.text_area[0].set_value("Que dit l'article 999 du Code de la famille ?")
                next(b for b in at.button if b.label == "Répondre").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any("Je ne trouve pas" in i.value for i in at.info))
                self.assertEqual(len(_MockLLMHandler.calls), 1)  # refus sans appel au modèle
            finally:
                rag.configurer_racine(ROOT)


if __name__ == "__main__":
    unittest.main()
