# Assistant juridique local — Sunu Droit (Groupe 4, IndabaX Sénégal 2026)

Agent conversationnel qui répond aux questions sur les textes officiels sénégalais et indique ses sources (titre, article, date, fichier). Interface Streamlit sombre aux couleurs du Sénégal (vert, jaune, rouge), sans barre latérale. Le pipeline du Groupe 4 est branché sur l'interface via **`rag.py`** (découpage par article, embeddings mContriever avec repli lexical hors ligne, index FAISS persistant, seuil de refus, prompt strict) et la rédaction est confiée à un modèle **Meta Llama** servi par vLLM/RunPod (API compatible OpenAI), configuré via le fichier **`.env`** du projet.

## Architecture

```
Utilisateur → Interface Streamlit (app.py)
                ├─ onglet 💬 Assistant → rag.py (FAISS) → Meta Llama (agent.py) → réponse sourcée
                ├─ onglet 📓 Notebook Groupe 4 → assistant_juridique_groupe4.ipynb
                └─ onglet 🎤 Présentation SunuDroit → SunuDroit_presentation.pptx
Serveur MCP (mcp_server.py) → rag.py (outil search_documents)
```

| Brique | Rôle | Fichier |
|---|---|---|
| `pypdfium2` / PyMuPDF (optionnel) | Lire le texte des PDF | `rag.py` (`lire_pdf`), `ingest.py` |
| Découpage par article | Repérer « Article N », titre + date depuis le nom du fichier | `rag.py` (`construire_corpus`) |
| Embeddings | mContriever (`facebook/mcontriever-msmarco`) si `torch` + `transformers` sont installés, sinon encodage lexical hors ligne | `rag.py` (`encoder`) |
| FAISS | Index vectoriel persistant `index/articles.faiss` + `index/articles.json` | `rag.py` (`construire_index`, `rechercher`) |
| Seuil & refus | Refus sans appeler le modèle sous `SEUIL` (0.40 mContriever) / `SEUIL_LEXICAL` (0.22 lexical) | `rag.py` (`repondre`) |
| Meta Llama via vLLM / RunPod | Client HTTP compatible OpenAI sans dépendance (`/models`, `/chat/completions`) | `agent.py` |
| Configuration `.env` | `agent.py` charge `.env` à l'import (stdlib, sans `python-dotenv`) ; l'interface, `rag.py` et MCP en héritent | `.env`, `.env.example` |
| Interface + `assets/` | Assistant, notebook, présentation, logos Meta et thème sombre aux couleurs du Sénégal | `app.py`, `assets/` |
| Notebook Groupe 4 | Pipeline Colab complet (corpus, recherche, modèle, Gradio, tests) | `assistant_juridique_groupe4.ipynb` |
| Présentation | Diaporama Sunu Droit (10 diapositives) | `SunuDroit_presentation.pptx` |
| MCP | Expose `search_documents(query, k)` | `mcp_server.py` |

### Intégration des livrables du Groupe 4 dans l'interface

- **`rag.py`** : l'interface importe directement ce module (plus de moteur dupliqué).
  - **Indexation** : pas de section d'import dans l'interface ; les PDF sont déposés dans `textes/` puis `python rag.py index` (ou `rag.construire_index()`) écrit `index/articles.faiss` + `index/articles.json` (un morceau par article, coupé à 1500 caractères).
  - **Recherche et réponse** : `rag.repondre(question, llm=LLMConfig(...))` cherche les `K=4` articles les plus proches, refuse clairement sous le seuil (`REFUS`), ou rédige avec le prompt strict du Groupe 4 (citation du titre, de l'article, de la date et de la phrase source). Une question sur un article précis (« Que dit l'article 147… ») retrouve l'article demandé ; un numéro absent (ex. article 999) déclenche le refus.
  - **Repli** : sans `API_KEY`, ou si le serveur ne répond pas, l'interface affiche les extraits les plus pertinents (mode extractif / secours) avec l'erreur exacte, et non une réponse inventée.
  - **CLI et MCP** : `python rag.py index|ask|check` reste utilisable, et `mcp_server.py` s'appuie sur `rag.rechercher` pour l'outil `search_documents`.
- **`assistant_juridique_groupe4.ipynb`** : onglet **📓 Notebook Groupe 4** — sections par responsable (Daouda KA corpus, Ababacar Sedikh GUEYE recherche, Ahmadoul Khadim GUEYE modèle/prompt, Kémo BADJI interface, Abdou Aziz SAMB tests), code consultable dans des expanders et bouton de téléchargement.
- **`SunuDroit_presentation.pptx`** : onglet **🎤 Présentation SunuDroit** — les 10 diapositives sont lues directement dans le `.pptx` (titre + contenu) et téléchargeables.
- **Dépendances optionnelles** : PyMuPDF (`fitz`) → repli `pypdfium2` ; `torch` + `transformers` (mContriever) → repli lexical hors ligne ; `.env` → chargé par `agent.py` sans dépendance ; `openai` → remplacé par le client stdlib `agent.py`.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optionnel pour le mode complet (équivalent notebook Colab) :

```bash
pip install pymupdf
pip install torch transformers   # embeddings mContriever (télécharge facebook/mcontriever-msmarco)
```

Sans ces paquets, tout fonctionne hors ligne : PyMuPDF → pypdfium2, mContriever → encodage lexical déterministe (`JURIDIQUE_EMBEDDING=lexical` permet de forcer ce mode).

## Configuration (.env)

Copier `.env.example` vers `.env` à la racine du projet (ignoré par git) et y renseigner la clé :

```bash
cp .env.example .env
```

```dotenv
BASE_URL=https://3mworg2ulu8jq-8000.proxy.runpod.net/v1
API_KEY=la_clé_affichée_à_l_écran
MODEL=
```

`agent.py` charge automatiquement ce `.env` à l'import, sans `python-dotenv` : l'interface, `rag.py` et `mcp_server.py` en hérent. Les variables d'environnement déjà définies gardent la priorité. `MODEL` est optionnel : laissé vide, le modèle est détecté via `GET /models`. Ne jamais committer `.env` ni la clé.

## Lancer l'interface Streamlit

Préparer `textes/` et l'index (une seule fois, ou après ajout de PDF) :

```bash
source .venv/bin/activate
python recolter_textes.py selection   # facultatif : télécharge les 18 textes de départ
python rag.py index                   # textes/*.pdf → index/articles.faiss + articles.json
streamlit run app.py
```

Puis ouvrir http://localhost:8501 :

1. La barre latérale a été retirée : la configuration vient de `.env` et l'index existant est chargé automatiquement (`892 articles · 1 PDF` et `Meta Llama configuré (.env)` sont affichés dans l'en-tête). Si l'index est absent, l'interface l'indique et demande `python rag.py index`.
2. **Poser une question** : la réponse s'affiche avec le modèle utilisé (« Généré par … », « Mode extractif », « Hors corpus — refus »), les sources (titre, article, date, fichier, score) et les extraits utilisés.
3. Onglets **📓 Notebook Groupe 4** et **🎤 Présentation SunuDroit** : consulter et télécharger les livrables du Groupe 4.

## Modèle Meta (Llama via vLLM / RunPod)

L'agent appelle une API compatible OpenAI (`GET /v1/models`, `POST /v1/chat/completions`). La configuration est lue dans `.env` à la racine (recommandé, chargé automatiquement) ou dans les variables d'environnement (`BASE_URL`, `API_KEY`, `MODEL`), qui restent prioritaires si elles sont déjà définies :

```bash
BASE_URL=https://3mworg2ulu8jq-8000.proxy.runpod.net/v1 API_KEY=ta_cle streamlit run app.py
```

Sans clé ou si le pod RunPod ne répond pas, l'interface bascule sur les extraits de `rag.py` et affiche l'erreur exacte. En ligne de commande (`python rag.py ask/check`), le `.env` est chargé de la même façon par `agent.py`.

Variables utiles de `rag.py` : `SEUIL` (0.40), `SEUIL_LEXICAL` (0.22), `K` (4), `JURIDIQUE_EMBEDDING=lexical` (force l'encodage lexical hors ligne).

## Utilisation en ligne de commande (rag.py)

```bash
python rag.py index            # textes/*.pdf → index/articles.faiss + index/articles.json
python rag.py ask "Quel est l'âge minimum pour le mariage ?"
python rag.py check            # diagnostic : /models + génération + témoin avec une fausse clé
```

Statuts possibles : `ok` (réponse rédigée), `refus` (hors corpus ou sous le seuil), `extraits_seuls` (pas de clé ou serveur indisponible).

## Serveur MCP (optionnel)

```bash
python mcp_server.py
```

Serveur MCP stdio qui construit l'index `rag.py` depuis `textes/` s'il est absent et expose l'outil `search_documents(query, k)`.

## Tests

```bash
python -m unittest discover -s tests -v
```

8 tests stdlib (`unittest`) couvrent : extraction PDF, chargement du `.env` sans écraser l'environnement et alimentation de `LLMConfig`, contexte TLS, indexation `rag.py` + recherche par article + article exact + refus + repli lexical, client HTTP OpenAI-compatible et repli en cas d'erreur (faux serveur local), et parcours Streamlit complet sans barre latérale (index absent puis construit, réponse générée avec le faux modèle Meta configuré par l'environnement, sources, refus article 999, onglets notebook/présentation et boutons de téléchargement).

---

## Corpus de textes juridiques sénégalais

### Contenu
- `index.csv` : sélection de départ de 18 textes vérifiés (Constitution, 11 décisions du Conseil constitutionnel, 5 textes de codes, 1 acte uniforme OHADA).
- `recolter_textes.py` : script de récolte (Python 3, bibliothèque standard uniquement).
- `textes/` : dossier créé par le script, où arrivent les PDF (ignoré par git).
- `index/` : index FAISS et métadonnées générés par `rag.py` (ignoré par git).

### Utilisation
```bash
python recolter_textes.py selection
python recolter_textes.py annees --index-seulement
python recolter_textes.py annees --types loi,ordonnance,decret,decision,code,constitution --max-mo 50
```
1. `selection` télécharge les 18 textes de `index.csv` dans `textes/`.
2. `annees --index-seulement` parcourt https://www.vie-publique.sn/documents/annee/1960 à 2026 et écrit `index_complet.csv` (titre, type, annee, date, url_source, page_source, nom_fichier) sans rien télécharger. Environ 13 000 documents, donc plusieurs heures avec 1 seconde de pause entre requêtes. On peut couper et relancer : le script reprend.
3. Ensuite on filtre par type avant de télécharger. Les PDF vont dans `textes/<annee>/`.

On peut se partager le travail par périodes : `--debut 1960 --fin 1990`, `--debut 1991 --fin 2010`, etc.

### À savoir
- Le site vie-publique.sn autorise l'usage par IA pour la consultation (RAG) mais pas l'entraînement (`Content-Signal: ai-input=yes, ai-train=no` dans son robots.txt). Utilisez le corpus pour la recherche de passages, pas pour un fine-tuning.
- Beaucoup de PDF anciens et les décisions du Conseil constitutionnel sont des scans : il faut un OCR (ex. `ocrmypdf --language fra entree.pdf sortie.pdf`) avant d'extraire le texte.
- Les Journaux officiels contiennent de nombreux textes à la fois, ils sont lourds. `--max-mo` permet de sauter les plus gros.
- Le Code du travail en vigueur est la loi 2026-19 ; il remplace la loi 97-17.
- Le Code pénal n'existe pas en version consolidée sur vie-publique.sn : on a la loi 2016-29 qui le modifie ; le texte de base (loi 65-60) et ses autres modifications arrivent par les archives par année.
- Le site du Conseil constitutionnel (conseilconstitutionnel.sn) bloque les robots ; ses décisions sont reprises sur vie-publique.sn.
- Les autres actes uniformes OHADA se téléchargent sur https://www.ohada.org/actes-uniformes/ (onglet Téléchargement de chaque acte).
