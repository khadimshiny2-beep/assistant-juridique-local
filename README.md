# Assistant juridique local (cas d'usage #1)

Agent conversationnel qui répond aux questions sur des textes officiels sénégalais et indique ses sources (fichier et page). Tout tourne en local : indexation vectorielle avec FAISS depuis une sélection de PDF fournie par l'utilisateur (import ou dossier `textes/`).

## Architecture

```
Utilisateur → Interface Streamlit → Agent → (MCP + FAISS) → Réponse sourcée
```

| Brique | Rôle | Fichier |
|---|---|---|
| `pypdfium2` | Lire le texte des PDF | `ingest.py` |
| Embeddings | Transformer le texte en vecteurs | `rag.py` |
| FAISS | Trouver les passages proches | `rag.py` |
| MCP | Exposer la recherche comme outil | `mcp_server.py` |
| vLLM + Glimmer (optionnel) | Rédiger la réponse | `agent.py` |

- `pypdfium2` n'est pas publié sur PyPI (`pip` ne le trouve pas) : l'encodage utilise `sentence-transformers` si le modèle `all-MiniLM-L6-v2` est déjà dans le cache local, sinon un encodage lexical déterministe (sac de mots haché) qui fonctionne hors ligne.
- Sans LLM configuré, l'agent renvoie une **réponse extractive** (le meilleur extrait et sa source) sans télécharger de modèle.
- `app.py` : interface Streamlit ; `agent.py` : rédaction ; `rag.py` : index FAISS ; `ingest.py` : extraction PDF ; `mcp_server.py` : serveur MCP stdio ; `recolter_textes.py` : récolte du corpus.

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
2. Poser une question : la réponse s'affiche avec ses sources et les extraits utilisés.

Pour remplir `textes/` avec la sélection fournie (18 textes de `index.csv`) :

```bash
python recolter_textes.py selection
```

## Réponse générative (optionnel, GPU)

Par défaut l'agent ne charge aucun LLM. Pour rédiger avec vLLM/Glimmer :

```bash
pip install vllm
JURIDIQUE_LLM_MODEL=/chemin/vers/le-modele-glimmer streamlit run app.py
```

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
