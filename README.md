# Assistant juridique local (cas d'usage #1)

Agent conversationnel qui répond aux questions sur des textes officiels sénégalais et indique ses sources (fichier et page). Interface Streamlit sombre aux couleurs de Meta, indexation vectorielle avec FAISS depuis une sélection de PDF fournie par l'utilisateur (import ou dossier `textes/`), et rédaction des réponses par un modèle **Meta Llama** servi par **vLLM** (API compatible OpenAI).

## Architecture

```
Utilisateur → Interface Streamlit → Agent → (MCP + FAISS) → Réponse sourcée
                                       └→ Meta Llama (vLLM, API OpenAI)
```

| Brique | Rôle | Fichier |
|---|---|---|
| `pypdfium2` | Lire le texte des PDF | `ingest.py` |
| Embeddings | Transformer le texte en vecteurs | `rag.py` |
| FAISS | Trouver les passages proches | `rag.py` |
| MCP | Exposer la recherche comme outil | `mcp_server.py` |
| Meta Llama + vLLM (via API OpenAI) | Rédiger la réponse | `agent.py` |
| Streamlit + `assets/` | Interface et logos Meta | `app.py` |

- L'encodage utilise `sentence-transformers` si le modèle `all-MiniLM-L6-v2` est déjà dans le cache local, sinon un encodage lexical déterministe (sac de mots haché) qui fonctionne hors ligne.
- Sans clé API (ou si le modèle Meta ne répond pas), l'agent renvoie une **réponse extractive de secours** : le meilleur extrait et sa source.
- `app.py` : interface Streamlit ; `agent.py` : client API OpenAI + rédaction ; `rag.py` : index FAISS ; `ingest.py` : extraction PDF ; `mcp_server.py` : serveur MCP stdio ; `recolter_textes.py` : récolte du corpus ; `assets/` : logo Meta et feuille de style.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer l'interface Streamlit

```bash
source .venv/bin/activate
streamlit run app.py
```

Puis ouvrir http://localhost:8501 :

1. Dans la barre latérale : importer des PDF, ou cliquer sur **Indexer le dossier textes/** si des PDF y sont déjà.
2. Section **Modèle Meta (Llama)** : coller l'`API_KEY` affichée sur la page RunPod (le `BASE_URL` est déjà prérempli) puis éventuellement **Tester la connexion**.
3. Poser une question : la réponse s'affiche avec le modèle qui l'a rédigée, ses sources et les extraits utilisés.

Pour remplir `textes/` avec la sélection fournie (18 textes de `index.csv`) :

```bash
python recolter_textes.py selection
```

## Modèle Meta (Llama via vLLM)

L'agent appelle une API compatible OpenAI (`/v1/models`, `/v1/chat/completions`) :

```
BASE_URL=https://3mworg2ulu8jq-8000.proxy.runpod.net/v1
API_KEY=la_clé_affichée_à_l_écran
```

Trois façons de fournir la clé (ne jamais la committer) :

1. **Interface** (recommandé) : la coller dans le champ `API_KEY` de la barre latérale (champ masqué, conservé seulement dans la session).
2. **Variables d'environnement** :
   ```bash
   BASE_URL=https://3mworg2ulu8jq-8000.proxy.runpod.net/v1 API_KEY=ta_cle streamlit run app.py
   ```
3. **Secrets Streamlit** : copier `.streamlit/secrets.toml.example` vers `.streamlit/secrets.toml` (ignoré par git) et y coller la clé.

Le champ `MODEL` est optionnel : laissé vide, le modèle est détecté automatiquement via `GET /models`. Sans clé, ou si le pod RunPod ne répond pas, l'interface bascule sur la réponse extractive et affiche l'erreur exacte.

## Serveur MCP (optionnel)

```bash
python mcp_server.py
```

Serveur MCP stdio qui indexe les PDF de `textes/` au démarrage et expose l'outil `search_documents(query, k)`.

## Tests

```bash
python -m unittest discover -s tests -v
```

---

## Corpus de textes juridiques sénégalais

### Contenu
- `index.csv` : sélection de départ de 18 textes vérifiés (Constitution, 11 décisions du Conseil constitutionnel, 5 textes de codes, 1 acte uniforme OHADA).
- `recolter_textes.py` : script de récolte (Python 3, bibliothèque standard uniquement).
- `textes/` : dossier créé par le script, où arrivent les PDF (ignoré par git).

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
