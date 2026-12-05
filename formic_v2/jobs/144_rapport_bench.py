# Formic V2 — assemble BENCHMARKS_PUBLICS_FORMIC_V2.md : tête rédigée (docs_gabarits/bench_tete.md), tableaux générés depuis
# results/bench_publics.json, méthode et limites (docs_gabarits/bench_methode.md). Usage : python -B 144_rapport_bench.py
import json
R = "/workspace/LUMEN_Q1_V3.1/formic_v2"; d = json.load(open(R + "/results/bench_publics.json")); a, b = d["tags"][:2]
NOM = {"BF16": "BF16 (origine)", "F14": "Formic V2, cœur 14 Go"}
def fr(x, n=1): return (f"{x:.{n}f}").replace(".", ",")
def pc(x, n=1): return fr(100 * x, n)
def sg(x, n=1): return ("+" if x >= 0 else "−") + fr(abs(100 * x), n)
def ic(c, n=1): return f"[{sg(c[0], n)} ; {sg(c[1], n)}]"
L = []
B = d["bfcl"]; cmp = B[f"{b}_moins_{a}"]
L += ["## 2. BFCL v4, catégories à un tour (mesuré)", "",
      f"| Groupe | Questions | {NOM[a]} | {NOM[b]} | Écart en points (IC 95 %) | Questions gagnées / perdues | McNemar p |", "|---|---:|---:|---:|---:|---:|---:|"]
def row(lab, key, va, vb):
    c = cmp[key]; return f"| {lab} | {c['n']} | {pc(va)} % | {pc(vb)} % | {sg(c['diff'])} {ic(c['ci95'])} | {c['gagne']} / {c['perd']} | {fr(c['mcnemar_p'], 3)} |"
def acc(t, f):
    det = json.load(open(f"{R}/results/bench_bfcl_detail_{t}.json")); v = [x["valid"] for x in det.values() if f(x["cat"])]; return sum(v) / len(v)
G = [("**Toutes les questions**", "toutes_questions", lambda c: True), ("Questions où un appel est attendu", "questions_avec_appel_attendu", lambda c: "relevance" not in c),
     ("Jeu d'origine (non « live »)", "non_live", lambda c: not c.startswith("live")), ("Jeu « live » (apporté par les utilisateurs)", "live", lambda c: c.startswith("live")),
     ("Questions pièges (aucun appel attendu)", "irrelevance (les deux)", lambda c: "irrelevance" in c)]
for lab, key, f in G: L.append(row(lab, key, acc(a, f), acc(b, f)))
L += ["", "Par catégorie :", "", f"| Catégorie | Questions | {NOM[a]} | {NOM[b]} | Écart en points (IC 95 %) |", "|---|---:|---:|---:|---:|"]
for c in B[a]["categories"]:
    x = B[a]["categories"][c]; y = B[b]["categories"][c]; k = cmp[c]
    L.append(f"| `{c}` | {x['n']} | {pc(x['acc'])} % | {pc(y['acc'])} % | {sg(k['diff'])} {ic(k['ci95'])} |")
ga = B[a]["agregats"]; gb = B[b]["agregats"]
L += ["", "Agrégats calculés comme le classement BFCL (moyenne des catégories « non live », moyenne pondérée des catégories « live ») :", "",
      f"| Agrégat | {NOM[a]} | {NOM[b]} |", "|---|---:|---:|"]
for k, lab in (("non_live_ast", "Non-Live AST"), ("live_ast", "Live AST"), ("irrelevance", "Irrelevance"), ("live_irrelevance", "Live irrelevance"), ("live_relevance", "Live relevance (16 questions)")):
    L.append(f"| {lab} | {pc(ga[k])} % | {pc(gb[k])} % |")
L += ["", f"Réponses arrêtées avant la fin de leur tour (règle des 160 jetons sans appel, ou plafond de 512 jetons) : {B[a]['sans_fin_de_tour']} pour {a}, {B[b]['sans_fin_de_tour']} pour {b}.", ""]
E = d["evalplus"]; ce = E[f"{b}_moins_{a}"]
L += ["## 3. EvalPlus : HumanEval+ et MBPP+ (mesuré)", "", f"| Jeu de tests | Problèmes | {NOM[a]} | {NOM[b]} | Écart en points (IC 95 %) | Gagnés / perdus | McNemar p |", "|---|---:|---:|---:|---:|---:|---:|"]
for ds, lab in (("humaneval", "HumanEval"), ("mbpp", "MBPP")):
    for kind, suf in (("base", " (tests d'origine)"), ("plus", "+ (tests renforcés)")):
        c = ce[f"{ds}_{kind}"]; L.append(f"| {lab}{suf} | {c['n']} | {pc(E[a][ds][kind])} % | {pc(E[b][ds][kind])} % | {sg(c['diff'])} {ic(c['ci95'])} | {c['gagne']} / {c['perd']} | {fr(c['mcnemar_p'], 3)} |")
for kind, lab in (("base", "Les deux, tests d'origine"), ("plus", "**Les deux, tests renforcés**")):
    c = ce[f"les_deux_{kind}"]; va = (E[a]["humaneval"][kind + "_ok"] + E[a]["mbpp"][kind + "_ok"]) / c["n"]; vb = (E[b]["humaneval"][kind + "_ok"] + E[b]["mbpp"][kind + "_ok"]) / c["n"]
    L.append(f"| {lab} | {c['n']} | {pc(va)} % | {pc(vb)} % | {sg(c['diff'])} {ic(c['ci95'])} | {c['gagne']} / {c['perd']} | {fr(c['mcnemar_p'], 3)} |")
sa = E[a]["generation"]; sb = E[b]["generation"]
L += ["", f"Réponses dont le bloc de code n'était pas fermé à 512 jetons (comptées telles quelles) : {sa['truncated']} sur {sa['n']} pour {a}, {sb['truncated']} sur {sb['n']} pour {b}.", ""]
open(R + "/docs_gabarits/bench_tables.md", "w").write("\n".join(L) + "\n")
import os
parts = [open(R + "/docs_gabarits/" + f).read() for f in ("bench_tete.md", "bench_tables.md", "bench_methode.md") if os.path.exists(R + "/docs_gabarits/" + f)]
open(R + "/BENCHMARKS_PUBLICS_FORMIC_V2.md", "w").write("\n".join(parts))
print("\n".join(L))
