"""Client minimal pour une API compatible OpenAI (vLLM / RunPod).

Aucune dependance externe : urllib de la bibliotheque standard. Sert a lister
les modeles (GET /models) et rediger une reponse (POST /chat/completions) avec
un modele Meta (Llama). La cle vient de l'environnement ou de l'interface.
"""
from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

DEFAULT_BASE_URL = "https://3mworg2ulu8jq-8000.proxy.runpod.net/v1"
_CERTIFICATS_SYSTEME = ("/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/cert.pem")


def charger_dotenv(chemin: Optional[Path] = None) -> None:
    """Charge un fichier .env (CLE=valeur) sans écraser les variables déjà définies.

    Sans dépendance externe : l'interface, rag.py et mcp_server.py en héritent
    automatiquement. Les variables déjà définies dans l'environnement sont conservées.
    """
    fichier = Path(chemin) if chemin is not None else Path(__file__).resolve().parent / ".env"
    try:
        lignes = fichier.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for ligne in lignes:
        ligne = ligne.strip()
        if not ligne or ligne.startswith("#"):
            continue
        if ligne.startswith("export "):
            ligne = ligne[7:].lstrip()
        cle, sep, valeur = ligne.partition("=")
        cle = cle.strip()
        if not sep or not cle:
            continue
        valeur = valeur.strip()
        if len(valeur) >= 2 and valeur[0] == valeur[-1] and valeur[0] in "\"'":
            valeur = valeur[1:-1]
        os.environ.setdefault(cle, valeur)


charger_dotenv()


def _ssl_context() -> ssl.SSLContext:
    """Contexte TLS avec un bundle CA valide (le Python miniconda du venv n'en a pas)."""
    env = os.environ.get("SSL_CERT_FILE")
    if env and os.path.isfile(env):
        return ssl.create_default_context(cafile=env)
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for bundle in _CERTIFICATS_SYSTEME:
        if os.path.isfile(bundle):
            return ssl.create_default_context(cafile=bundle)
    return ssl.create_default_context()


@dataclass
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = ""
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            base_url=(os.environ.get("BASE_URL") or DEFAULT_BASE_URL).strip(),
            api_key=(os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip(),
            model=(os.environ.get("MODEL") or os.environ.get("JURIDIQUE_LLM_MODEL") or "").strip(),
        )

    @property
    def configured(self) -> bool:
        return bool(self.base_url.strip() and self.api_key.strip())


def _http_json(method: str, url: str, api_key: str, payload: Optional[dict] = None,
               timeout: float = 120.0):
    """Appel HTTP JSON vers une API compatible OpenAI, avec erreurs lisibles."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Cloudflare (proxy RunPod) bloque l'User-Agent par défaut « Python-urllib ».
            "User-Agent": "assistant-juridique-local/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300].strip()
        hint = ""
        if exc.code == 404:
            hint = " — vérifiez que le pod RunPod est démarré et que BASE_URL se termine par /v1"
        raise RuntimeError(f"HTTP {exc.code} sur {url}{hint}" + (f" : {detail}" if detail else "")) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connexion impossible à {url} : {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Délai dépassé ({timeout:.0f} s) pour {url}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Réponse non JSON de {url} : {body[:200]}") from exc


def list_models(config: LLMConfig) -> List[str]:
    """Liste les modeles servis par l'API (GET /models)."""
    base = config.base_url.rstrip("/")
    data = _http_json("GET", f"{base}/models", config.api_key, timeout=min(config.timeout, 30.0))
    return [str(item.get("id")) for item in data.get("data", []) if item.get("id")]


def chat_completion(
    config: LLMConfig,
    messages: List[dict],
    temperature: float = 0.2,
    max_tokens: int = 700,
) -> tuple[str, str]:
    """Envoie la conversation au modele (POST /chat/completions). Retourne (texte, modele)."""
    base = config.base_url.rstrip("/")
    model = config.model.strip() or next(iter(list_models(config)), "")
    if not model:
        raise RuntimeError("Aucun modèle disponible sur l'API (GET /models est vide).")
    data = _http_json(
        "POST",
        f"{base}/chat/completions",
        config.api_key,
        payload={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=config.timeout,
    )
    try:
        text = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"Réponse inattendue du modèle : {str(data)[:200]}") from exc
    return text, model
