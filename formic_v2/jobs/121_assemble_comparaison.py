"""Formic V2 — assemble COMPARAISON_GGUF_FORMIC_V2.md : tête (docs_gabarits/comparaison_tete.md, rédigée à la main à partir de
results/classement_gguf.json et results/classement_gguf_complements.json), tableaux générés par jobs/120_classement_gguf.py
(docs_gabarits/classement_gguf_tables.md), méthode et limites (docs_gabarits/comparaison_methode.md), budget (results/budget_pod.json).
  python -B 121_assemble_comparaison.py"""
import os, json
R = "/workspace/LUMEN_Q1_V3.1/formic_v2"; G = R + "/docs_gabarits"
b = json.load(open(R + "/results/budget_pod.json")); j = b["journal"][-1]; credit = b["credit_initial_usd"] + sum(a["usd"] for a in b["ajouts_declares_usd"])
def f(x, n=1): return ("%.*f" % (n, x)).replace(".", ",")
h = j["heures_ecoulees"]; hh = int(h); mm = int(round((h - hh) * 60))
fin = "\n".join([
    "## 7. Budget et état du pod", "",
    f"* Dernière ligne du journal ({j['utc']}) : {hh} h {mm:02d} de pod, ~{f(j['depense_estimee_usd'])} $ dépensés sur {f(credit, 0)} $ déclarés "
    f"({f(b['credit_initial_usd'], 0)} $ au départ, {f(credit - b['credit_initial_usd'], 0)} $ ajoutés par l'opérateur le 5 décembre à 08:55 UTC), ~{f(j['credit_restant_estime_usd'])} $ restants (estimé : heures × 2,72 $).",
    "* Cette suite a coûté environ 1 h 35 de pod : 30 min pour le paquet (passe, mesures, relecture, table PLE, MTP, Vision), 51 min pour les quatre GGUF (12 à 16 min chacun, appels d'outil compris), le reste en préparation et en rédaction pendant que le GPU travaillait.",
    "* Les quatre GGUF ont été supprimés du pod après leur mesure (`results/gguf_<nom>.json` garde la provenance et les SHA-256).",
    "* La file GPU est vide. **Le pod n'est plus utile que pour télécharger le paquet** (`/workspace/export/formic_v2_coeur14go/`, 24,5 Go), qui disparaît à l'arrêt.", ""])
doc = open(G + "/comparaison_tete.md").read() + open(G + "/classement_gguf_tables.md").read() + "\n" + open(G + "/comparaison_methode.md").read() + "\n" + fin
assert "{{" not in doc
open(R + "/COMPARAISON_GGUF_FORMIC_V2.md", "w").write(doc); print(len(doc.splitlines()), "lignes écrites dans COMPARAISON_GGUF_FORMIC_V2.md")
