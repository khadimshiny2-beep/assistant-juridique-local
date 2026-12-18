#!/usr/bin/env python3
"""
Récolte des textes juridiques sénégalais (PDF) depuis vie-publique.sn.

Deux modes :

  1) selection : télécharge la sélection de départ listée dans index.csv
       python recolter_textes.py selection

  2) annees : parcourt les archives par année
     (https://www.vie-publique.sn/documents/annee/1960 ... /2026),
     construit index_complet.csv (avec la colonne annee), puis télécharge.
       python recolter_textes.py annees --index-seulement        # étape 1 : l'index seul
       python recolter_textes.py annees --types loi,decret,decision,code,ordonnance
                                                                  # étape 2 : télécharger
     Options utiles : --debut 1960 --fin 2026 --delai 1.0 --max-mo 50

Le script reprend là où il s'est arrêté : les pages déjà indexées et les
fichiers déjà présents sont sautés. Uniquement la bibliothèque standard Python.
"""
import argparse
import csv
import html
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin

BASE = "https://www.vie-publique.sn"
UA = "Mozilla/5.0 (projet etudiant assistant-juridique; recolte de textes publics)"
ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER_TEXTES = os.path.join(ICI, "textes")
INDEX_SELECTION = os.path.join(ICI, "index.csv")
INDEX_COMPLET = os.path.join(ICI, "index_complet.csv")
COLONNES = ["titre", "type", "annee", "date", "url_source", "page_source", "nom_fichier"]

MOIS = ("janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
        "septembre|octobre|novembre|décembre|decembre")


def lire(url, delai, essais=3):
    for i in range(essais):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(delai)
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            print(f"  ! {url} -> HTTP {e.code}, nouvel essai")
        except Exception as e:  # réseau
            print(f"  ! {url} -> {e}, nouvel essai")
        time.sleep(5 * (i + 1))
    return None


def telecharger(url, chemin, delai, max_mo=None):
    if os.path.exists(chemin) and os.path.getsize(chemin) > 0:
        return "deja"
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=180) as r:
            taille = int(r.headers.get("Content-Length") or 0)
            if max_mo and taille > max_mo * 1024 * 1024:
                return f"saute ({taille // (1024*1024)} Mo)"
            tmp = chemin + ".part"
            with open(tmp, "wb") as f:
                while True:
                    bloc = r.read(1 << 16)
                    if not bloc:
                        break
                    f.write(bloc)
        with open(tmp, "rb") as f:
            debut = f.read(5)
        if debut != b"%PDF-":
            os.remove(tmp)
            return "pas un PDF (page web au lieu du fichier)"
        os.replace(tmp, chemin)
        time.sleep(delai)
        return "ok"
    except Exception as e:
        return f"erreur: {e}"


def slug(texte, n=80):
    t = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()
    t = re.sub(r"[^A-Za-z0-9]+", "-", t).strip("-").lower()
    return t[:n].strip("-") or "document"


def deviner_type(titre):
    t = titre.lower()
    regles = [
        ("journal_officiel", ["journal officiel", "jors"]),
        ("decision", ["décision", "decision", "arrêt", "arret"]),
        ("code", ["code "]),
        ("constitution", ["constitution"]),
        ("projet_loi", ["projet de loi", "proposition de loi"]),
        ("loi", ["loi "]),
        ("ordonnance", ["ordonnance"]),
        ("decret", ["décret", "decret"]),
        ("arrete", ["arrêté", "arrete"]),
        ("rapport", ["rapport"]),
        ("budget", ["budget", "loi de finances"]),
    ]
    for ty, mots in regles:
        if any(m in t for m in mots):
            return ty
    return "autre"


class Liens(HTMLParser):
    """Récupère les liens /documents/<id>/... et le texte qu'ils contiennent."""

    def __init__(self):
        super().__init__()
        self.liens, self._pile = [], []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href") or ""
            self._pile.append([href, []])

    def handle_data(self, data):
        for item in self._pile:
            item[1].append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._pile:
            href, morceaux = self._pile.pop()
            if re.match(r"^(https://www\.vie-publique\.sn)?/documents/\d+(/|$)", href):
                self.liens.append((href, " ".join(" ".join(morceaux).split())))


def docs_d_une_page(page_html):
    p = Liens()
    p.feed(page_html)
    vus, out = set(), []
    for href, texte in p.liens:
        url = urljoin(BASE, href)
        m = re.search(r"/documents/(\d+)", url)
        if not m or m.group(1) in vus:
            continue
        vus.add(m.group(1))
        out.append((m.group(1), url, texte))
    return out


def pdf_de_la_page(page_html):
    m = re.search(r'href="((?:https://www\.vie-publique\.sn)?/docs/[^"]+?\.pdf)"', page_html)
    if not m:
        m = re.search(r'((?:https://www\.vie-publique\.sn)?/docs/[A-Za-z0-9\-]+/[^"\'<>\s]+?\.pdf)', page_html)
    if not m:
        m = re.search(r'href="((?:https://www\.vie-publique\.sn)?/pdf/[^"]+?\.pdf)"', page_html)
    return urljoin(BASE, html.unescape(m.group(1))) if m else None


def titre_de_la_page(page_html, defaut):
    m = re.search(r"<h1[^>]*>(.*?)</h1>", page_html, re.S)
    if m:
        t = " ".join(re.sub(r"<[^>]+>", " ", m.group(1)).split())
        if t:
            return html.unescape(t)
    m = re.search(r"<title>(.*?)</title>", page_html, re.S)
    if m:
        return html.unescape(m.group(1).split("|")[0].strip())
    return defaut


def date_de_la_page(page_html):
    m = re.search(rf"\b(\d{{1,2}}(?:er)?\s+(?:{MOIS})\s+\d{{4}})\b", page_html, re.I)
    return m.group(1) if m else ""


def lire_index(chemin):
    if not os.path.exists(chemin):
        return []
    with open(chemin, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mode_selection(args):
    lignes = lire_index(INDEX_SELECTION)
    print(f"{len(lignes)} textes dans index.csv")
    for i, l in enumerate(lignes, 1):
        chemin = os.path.join(DOSSIER_TEXTES, l["nom_fichier"])
        url = l["url_source"]
        res = telecharger(url, chemin, args.delai, args.max_mo)
        if res not in ("ok", "deja") and "vie-publique" in l.get("page_source", ""):
            page = lire(l["page_source"], args.delai)
            if page:
                autre = pdf_de_la_page(page.decode("utf-8", "replace"))
                if autre and autre != url:
                    res = telecharger(autre, chemin, args.delai, args.max_mo)
        print(f"[{i}/{len(lignes)}] {l['nom_fichier']}: {res}")


def mode_annees(args):
    deja = {r["page_source"]: r for r in lire_index(INDEX_COMPLET)}
    nouveau = not os.path.exists(INDEX_COMPLET)
    f = open(INDEX_COMPLET, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLONNES)
    if nouveau:
        w.writeheader()

    for annee in range(args.debut, args.fin + 1):
        print(f"\n=== {annee} ===")
        page_num, total = 1, 0
        while True:
            url = f"{BASE}/documents/annee/{annee}" + (f"?page={page_num}" if page_num > 1 else "")
            brut = lire(url, args.delai)
            if not brut:
                break
            docs = docs_d_une_page(brut.decode("utf-8", "replace"))
            if not docs:
                break
            for doc_id, page_url, texte in docs:
                if page_url in deja:
                    continue
                pb = lire(page_url, args.delai)
                if not pb:
                    continue
                ph = pb.decode("utf-8", "replace")
                pdf = pdf_de_la_page(ph)
                if not pdf:
                    continue
                titre = titre_de_la_page(ph, texte)
                ligne = {
                    "titre": titre,
                    "type": deviner_type(titre),
                    "annee": str(annee),
                    "date": date_de_la_page(ph),
                    "url_source": pdf,
                    "page_source": page_url,
                    "nom_fichier": f"{annee}/{doc_id}_{slug(titre)}.pdf",
                }
                w.writerow(ligne)
                f.flush()
                deja[page_url] = ligne
                total += 1
            page_num += 1
            if page_num > 500:  # garde-fou
                break
        print(f"  {total} nouveaux documents indexés")
    f.close()
    print(f"\nIndex écrit : {INDEX_COMPLET} ({len(deja)} lignes)")

    if args.index_seulement:
        return
    types = set(t.strip() for t in args.types.split(",")) if args.types else None
    lignes = [r for r in deja.values() if not types or r["type"] in types]
    lignes = [r for r in lignes if args.debut <= int(r["annee"]) <= args.fin]
    print(f"\nTéléchargement de {len(lignes)} PDF dans {DOSSIER_TEXTES}")
    for i, l in enumerate(lignes, 1):
        res = telecharger(l["url_source"], os.path.join(DOSSIER_TEXTES, l["nom_fichier"]),
                          args.delai, args.max_mo)
        print(f"[{i}/{len(lignes)}] {l['nom_fichier']}: {res}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["selection", "annees"])
    ap.add_argument("--debut", type=int, default=1960)
    ap.add_argument("--fin", type=int, default=2026)
    ap.add_argument("--delai", type=float, default=1.0, help="pause en secondes entre deux requêtes")
    ap.add_argument("--index-seulement", action="store_true", help="construit index_complet.csv sans télécharger")
    ap.add_argument("--types", default="", help="ex: loi,decret,decision,code,ordonnance,constitution")
    ap.add_argument("--max-mo", type=float, default=None, help="saute les PDF plus gros que N Mo")
    args = ap.parse_args()
    if args.mode == "selection":
        mode_selection(args)
    else:
        mode_annees(args)


if __name__ == "__main__":
    sys.exit(main())
