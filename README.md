# Assistant juridique local — Sunu Droit (Groupe 1, IndabaX Sénégal 2026)

Agent conversationnel qui répond aux questions sur les textes officiels sénégalais et indique ses sources (titre, article, date, fichier). Interface Streamlit sombre aux couleurs de Meta. Le pipeline du Groupe 1 est branché sur l'interface via **`rag.py`** (découpage par article, embeddings mContriever avec repli lexical hors ligne, index FAISS persistant, seuil de refus, prompt strict) et la rédaction est confiée à un modèle **Meta Llama** servi par vLLM/RunPod (API compatible OpenAI).

## Architecture

```
Utilisateur → Interface Streamlit (app.py)
                ├─ onglet 💬 Assistant → rag.py (FAISS) → Meta Llama (agent.py) → réponse sourcée
                ├─ onglet 📓 Notebook Groupe 1 → assistant_juridique_groupe1.ipynb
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
| Interface + `assets/` | Assistant, notebook, présentation, logos Meta et thème sombre | `app.py`, `assets/` |
| Notebook Groupe 1 | Pipeline Colab complet (corpus, recherche, modèle, Gradio, tests) | `assistant_juridique_groupe1.ipynb` |
| Présentation | Diaporama Sunu Droit (10 diapositives) | `SunuDroit_presentation.pptx` |
| MCP | Expose `search_documents(query, k)` | `mcp_server.py` |

### Intégration des livrables du Groupe 1 dans l'interface

- **`rag.py`** : l'interface importe directement ce module (plus de moteur dupliqué).
  - **Indexation** : barre latérale → import de PDF (copiés dans `textes/`) ou **Indexer le dossier textes/** → `rag.construire_index()` écrit `index/articles.faiss` + `index/articles.json` (un morceau par article, coupé à 1500 caractères).
  - **Recherche et réponse** : `rag.repondre(question, llm=LLMConfig(...))` cherche les `K=4` articles les plus proches, refuse clairement sous le seuil (`REFUS`), ou rédige avec le prompt strict du Groupe 1 (citation du titre, de l'article, de la date et de la phrase source). Une question sur un article précis (« Que dit l'article 147… ») retrouve l'article demandé ; un numéro absent (ex. article 999) déclenche le refus.
  - **Repli** : sans `API_KEY`, ou si le serveur ne répond pas, l'interface affiche les extraits les plus pertinents (mode extractif / secours) avec l'erreur exacte, et non une réponse inventée.
  - **CLI et MCP** : `python rag.py index|ask|check` reste utilisable, et `mcp_server.py` s'appuie sur `rag.rechercher` pour l'outil `search_documents`.
- **`assistant_juridique_groupe1.ipynb`** : onglet **📓 Notebook Groupe 1** — sections par responsable (Daouda KA corpus, Ababacar Sedikh GUEYE recherche, Ahmadoul Khadim GUEYE modèle/prompt, Kémo BADJI interface, Abdou Aziz SAMB tests), code consultable dans des expanders et bouton de téléchargement.
- **`SunuDroit_presentation.pptx`** : onglet **🎤 Présentation SunuDroit** — les 10 diapositives sont lues directement dans le `.pptx` (titre + contenu) et téléchargeables.
- **Dépendances optionnelles** : PyMuPDF (`fitz`) → repli `pypdfium2` ; `torch` + `transformers` (mContriever) → repli lexical hors ligne ; `python-dotenv` → facultatif ; `openai` → remplacé par le client stdlib `agent.py`.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optionnel pour le mode complet (équivalent notebook Colab) :

```bash
pip install pymupdf python-dotenv
pip install torch transformers   # embeddings mContriever (télécharge facebook/mcontriever-msmarco)
```

Sans ces paquets, tout fonctionne hors ligne : PyMuPDF → pypdfium2, mContriever → encodage lexical déterministe (`JURIDIQUE_EMBEDDING=lexical` permet de forcer ce mode).

## Lancer l'interface Streamlit

```bash
source .venv/bin/activate
streamlit run app.py
```

Puis ouvrir http://localhost:8501 :

1. Barre latérale **1. Préparer les documents** : importer des PDF ou cliquer sur **Indexer le dossier textes/** (les PDF importés sont enregistrés dans `textes/` puis indexés par `rag.py`). L'index est persistant dans `index/` (ignoré par git).
2. **2. Modèle Meta (Llama)** : coller l'`API_KEY` affichée sur RunPod dans le champ masqué (le `BASE_URL` est déjà prérempli) ; **Tester la connexion** vérifie `GET /models`.
3. **3. Poser une question** : la réponse s'affiche avec le modèle utilisé (« Généré par … », « Mode extractif », « Hors corpus — refus »), les sources (titre, article, date, fichier, score) et les extraits utilisés.
4. Onglets **📓 Notebook Groupe 1** et **🎤 Présentation SunuDroit** : consulter et télécharger les livrables du Groupe 1.

Pour remplir `textes/` avec la sélection fournie (18 textes de `index.csv`) :

```bash
python recolter_textes.py selection
```

## Modèle Meta (Llama via vLLM / RunPod)

L'agent appelle une API compatible OpenAI (`GET /v1/models`, `POST /v1/chat/completions`) :

```
BASE_URL=https://3rnworg2ulu8jq-8000.proxy.runpod.net/v1
API_KEY=la_clé_affichée_à_l_écran
```

Trois façons de fournir la clé (ne jamais la committer) :

1. **Interface** (recommandé) : la coller dans le champ `API_KEY` de la barre latérale (champ masqué, conservé seulement dans la session).
2. **Variables d'environnement** :
   ```bash
   BASE_URL=https://3rnworg2ulu8jq-8000.proxy.runpod.net/v1 API_KEY=ta_cle streamlit run app.py
   ```
3. **Secrets Streamlit** : copier `.streamlit/secrets.toml.example` vers `.streamlit/secrets.toml` (ignoré par git) et y coller la clé.

Le champ `MODEL` est optionnel : laissé vide, le modèle est détecté automatiquement via `GET /models`. Sans clé ou si le pod RunPod ne répond pas, l'interface bascule sur les extraits de `rag.py` et affiche l'erreur exacte. En ligne de commande (`python rag.py ask/check`), les variables `BASE_URL`, `API_KEY`, `MODEL` (ou un fichier `.env` si `python-dotenv` est installé) sont lues.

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

7 tests stdlib (`unittest`) couvrent : extraction PDF, indexation `rag.py` + recherche par article + article exact + refus + repli lexical, client HTTP OpenAI-compatible et repli en cas d'erreur (faux serveur local), parcours Streamlit complet (indexation du dossier `textes/`, réponse générée avec le faux modèle Meta, sources, refus article 999, onglets notebook/présentation et boutons de téléchargement), et sauvegarde sécurisée des PDF importés.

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

---

## Moteur mContriever branché sur l'interface (`app_moteur.py`)

Version qui suit le cahier des charges : extraction PyMuPDF, **découpage par article** (Article premier, Article 2, Art. 3…),
métadonnées titre / date / article, embeddings **mContriever** (`facebook/mcontriever-msmarco`, mean pooling, vecteurs normalisés),
index FAISS + métadonnées JSON, **refus** si le meilleur score est sous le seuil (0,60), réponses citant titre, article, date et extrait.
Mention affichée : « Cet outil informe et ne remplace pas un juriste ».

| Fichier | Rôle |
|---|---|
| `moteur_rag.py` | extraction, découpage, index, recherche, génération (CLI : `index`, `ask`, `check`) |
| `app_moteur.py` | l'interface Streamlit de l'équipe, branchée sur `moteur_rag.repondre()` |
| `tests_seuil.py` | calibrage du seuil (questions couvertes / hors corpus) |

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-moteur.txt
copy .env.example .env        # puis y coller la clé API (jamais dans le code ; .env est ignoré par git)
```

Textes (le nom du fichier donne le titre et la date) :
```powershell
mkdir textes
$B = "https://www.vie-publique.sn/docs"
curl.exe -L -o "textes/Code_de_la_famille_(loi_72-61)_du_12_juin_1972.pdf" "$B/7f39d071-c466-43bd-89f1-5eea50285d23/code-famille-senegal.pdf"
curl.exe -L -o "textes/Constitution_du_Sénégal_(loi_2001-03)_du_22_janvier_2001.pdf" "$B/33b34854-5e42-4e96-aeae-fdcb045af452/constitution-senegal.pdf"
curl.exe -L -o "textes/Loi_2008-12_sur_la_protection_des_données_à_caractère_personnel_du_25_janvier_2008.pdf" "$B/b1d86a17-d452-4546-a8a4-3fff87c1b05a/loi-protection-donnees-a-caractere-personnel.pdf"
```

```powershell
.\.venv\Scripts\python.exe moteur_rag.py check     # serveur, modèle via /models, génération, test de la clé
.\.venv\Scripts\python.exe moteur_rag.py index     # ~1 100 articles ; ~25 min sur un CPU 2 cœurs
.\.venv\Scripts\python.exe moteur_rag.py ask "Quel est l'âge minimum pour se marier ?"
.\.venv\Scripts\python.exe -m streamlit run app_moteur.py
```

Résultats mesurés : la question sur l'âge du mariage renvoie le Code de la famille, art. 111 (12 juin 1972) avec l'extrait exact.
Scores : questions couvertes 0,64–0,71, hors corpus 0,43–0,55 (9 questions seulement : à compléter).
Sans serveur (pare-feu du Wi-Fi META, pod arrêté), l'outil affiche les articles trouvés avec leurs extraits, sans synthèse.
