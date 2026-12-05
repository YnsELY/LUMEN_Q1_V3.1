"""Formic V2 — insère dans RECETTE_LUMEN_FORMIC_V2.md la section « 4 bis. La recette aux autres tailles » (multiplicateur et débits
réels par famille de chaque paquet de la grille), à partir de results/variant_R*.json et des manifestes. CPU seulement. Idempotent.
Usage : python -B 064_recette_tailles.py R6p3 R10 R11 R14 R15 R18 R21 R23"""
import sys, json, collections
ROOT = "/workspace/LUMEN_Q1_V3.1/formic_v2"; RES = ROOT + "/results"; vids = sys.argv[1:]
def fr(x, n=2): return (("%." + str(n) + "f") % x).replace(".", ",")
FAM = ["experts", "deltanet", "qsa", "partage", "tete", "embed", "hc"]
rows = []
for v in vids:
    V = json.load(open(f"{RES}/variant_{v}.json")); info = V["info"]; m = json.load(open(f"{RES}/manifests/manifest_{v}.json")); B = collections.Counter(); N = collections.Counter()
    for k, e in m.items():
        if e["kind"] != "e8": continue
        f = ("experts" if ".mlp.experts." in k else "partage" if "shared_expert" in k else "hc" if "hyper_connection" in k else "deltanet" if ".linear_attn." in k
             else "qsa" if ".self_attn." in k else "tete" if "lm_head" in k else "embed" if "embed" in k else None)
        assert f, k
        B[f] += e["bytes"]; N[f] += e["shape"][0] * e["shape"][1]
    d = json.load(open(f"{RES}/pq_dev_{v}.json"))
    rows.append("| %s Go | %s | " % (fr(info["core_bytes_real"] / 1e9), fr(V["spec"]["mult"]["experts"], 6)) + " | ".join(fr(8 * B[f] / N[f]) for f in FAM) +
                " | %s | %s / %s / %s |" % (fr(info["real_bpw_e8"], 3), fr(d["by_domain"]["agentic"]["kl"], 3), fr(d["agentic"]["written"]["kl"], 4), fr(d["kl_macro"], 3)))
sec = "\n".join(["## 4 bis. La recette aux autres tailles (phase D, mesuré)", "",
    "Mêmes rapports de multiplicateurs à toutes les tailles ; seul `m` change, calé sur le budget de cœur. Débits **réels** des fichiers FE8",
    "(bits par poids). KL sur la sélection P-Q dev : agentique / jetons écrits / globale. Chaque ligne est un paquet relu depuis ses",
    "fichiers sans une différence (`results/manifests/manifest_R*.json`). Machines et vitesses : `GRILLE_TAILLE_KL_VITESSE.md`.", "",
    "| Cœur en VRAM | m (experts) | Experts routés | DeltaNet | QSA | Expert partagé | Tête | `embed` | Connexions hyper | Moyenne E8 | KL agentique / écrits / globale |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"] + rows + ["",
    "Le coût « idéal » affiché par la passe (`ideal_bykind` dans `variant_R*.json`) est faux au-delà de ~8 bpw (connexions hyper des cœurs de",
    "18 Go et plus) ; seuls les octets réels font foi.", "",
    "La tête absorbe le reliquat du budget : son débit réel s'écarte donc un peu du nominal (celui de DeltaNet et de QSA), de 0 à +0,6 bit",
    "selon la taille. À 6,3 Go, une première passe (R6p3, hors grille) avait poussé la tête à 1,32 bpw : à ce débit les experts coûtent plus",
    "que l'estimation étalonnée à 11 Go. La ligne 6,30 Go ci-dessus est la passe refaite avec un plan recalé (R6p3b).", "", ""])
p = ROOT + "/RECETTE_LUMEN_FORMIC_V2.md"; s = open(p).read()
if "## 4 bis." in s: s = s[:s.index("## 4 bis.")] + s[s.index("## 5. Reproduire"):]
i = s.index("## 5. Reproduire"); s = s[:i] + sec + s[i:]
open(p, "w").write(s); print("section 4 bis écrite :", len(rows), "tailles")
