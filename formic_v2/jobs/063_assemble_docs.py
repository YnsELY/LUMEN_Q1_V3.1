"""Formic V2 — assemble GRILLE_TAILLE_KL_VITESSE.md et RAPPORT_FORMIC_V2_PHASE1.md à partir des gabarits (docs_gabarits/) et des tableaux
produits par 061_grille.py et 050_vitesse.py. CPU seulement. Les nombres des tableaux viennent des JSON de results/ ; le texte des
gabarits est écrit à la main. Usage : python -B 063_assemble_docs.py R6p3 R10 R11 R14 R15 R18 R21 R23
Avec --faits : imprime seulement les chiffres clés par taille (pour relire le texte écrit à la main)."""
import os, sys, json, subprocess
ROOT = "/workspace/LUMEN_Q1_V3.1/formic_v2"; RES = ROOT + "/results"; PY = sys.executable; GAB = ROOT + "/docs_gabarits"
faits = "--faits" in sys.argv; vids = [a for a in sys.argv[1:] if not a.startswith("--")]
# --essai=R15=R14,R23=R21 : essai de l'assemblage avant la fin de la grille (tailles manquantes remplacées, sortie dans --sortie=DOSSIER)
ALIAS = dict(x.split("=") for a in sys.argv[1:] if a.startswith("--essai=") for x in a[8:].split(","))
OUT = next((a[9:] for a in sys.argv[1:] if a.startswith("--sortie=")), ROOT)
assert not ALIAS or OUT != ROOT, "un essai ne doit pas écrire les documents réels"
def run(*a):
    r = subprocess.run([PY, "-B"] + list(a), capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout
run(ROOT + "/jobs/050_vitesse.py", *vids); run(ROOT + "/jobs/061_grille.py", *vids)
T = json.load(open(RES + "/grille_tables.json")); SP = json.load(open(RES + "/vitesse.json"))
def fr(x, n=3): return (("%." + str(n) + "f") % x).replace(".", ",")
# --- courbe de la table PLE
c = json.load(open(RES + "/ple_courbe.json")); L = ["| Débit de la table PLE | Octets réels | KL agentique | Jetons écrits | Jetons lus | KL globale | Code | Relecture de 3 fragments |", "|---|---:|---:|---:|---:|---:|---:|---|"]
for p in c["points"]:
    L.append("| %s | %s Go | %s | %s | %s | %s | %s | %s |" % ("BF16 (table du professeur)" if p["bits"] == 16 else "%g bits (%s bpw réels)" % (p["bits"], fr(8 * p["real_bytes"] / (160003584 * 128), 2)), fr(p["real_bytes"] / 1e9, 2),
             fr(p["kl_agentic"]), fr(p["kl_written"], 4), fr(p["kl_read"]), fr(p["kl_macro"]), fr(p["by_domain"]["code"]), "—" if p["bits"] == 16 else ("0 différence" if p.get("reread_mismatch") == 0 else "%s différences" % p.get("reread_mismatch"))))
PLE = "\n".join(L)
# --- MTP
acc = json.load(open(RES + "/mtp_acceptance.json")); t = json.load(open(RES + "/mtp_acceptance_professeur.json"))
M = ["| Modèle principal | MTP | Jetons par passe | Acceptation | Appels d'outil | Conversation | Raisonnement |", "|---|---|---:|---:|---:|---:|---:|"]
def row(main, mtp, r): return "| %s | %s | %s | %s %% | %s %% | %s %% | %s %% |" % (main, mtp, fr(r["tokens_per_pass"]), fr(100 * r["acceptance"], 1), fr(100 * r["by_kind"]["appel_outil"]["acceptance"], 1), fr(100 * r["by_kind"]["conversation"]["acceptance"], 1), fr(100 * r["by_kind"]["raisonnement"]["acceptance"], 1))
M.append(row("BF16", "BF16", t["professeur_mtp_bf16"])); M.append(row("BF16", "E8 à 4,00 bpw", t["professeur_mtp_4bpw"])); M.append(row("BF16", "E8 à 3,01 bpw", t["professeur_mtp_3bpw"])); M.append(row("BF16", "E8 à 2,52 bpw", t["professeur_mtp_2p5bpw"]))
stu = sorted((json.load(open(f"{RES}/variant_{k}.json"))["info"]["core_bytes_real"], k) for k in acc if k != "eleve")
for cb, k in stu: M.append(row(("Recette R, cœur %s Go, première passe hors grille (tête à 1,32 bpw)" if k == "R6p3" else "**Recette R, cœur %s Go**") % fr(cb / 1e9, 2), "E8 à 4,00 bpw", acc[k]))
MTP = "\n".join(M)
# --- étalonnage de la vitesse, budget
f = SP["calibration"]["fit"]
CAL = "RTX 3090 : rendement %s, %s µs par lancement ; MacBook Air M3 : rendement %s, %s µs par lancement" % (fr(f["RTX 3090"]["eta"], 2), fr(f["RTX 3090"]["t_launch_us"], 1), fr(f["MacBook Air M3 24 Go"]["eta"], 2), fr(f["MacBook Air M3 24 Go"]["t_launch_us"], 1))
J = json.load(open(RES + "/budget_pod.json"))["journal"]; b = J[-1]
B = ["| Heure (UTC) | Étape | Heures écoulées | Dépense estimée | Crédit restant estimé |", "|---|---|---:|---:|---:|"]
for e in J: B.append("| %s | %s | %s | %s $ | %s $ |" % (e["utc"][5:16].replace("T", " "), e["etape"], fr(e["heures_ecoulees"], 2), fr(e["depense_estimee_usd"], 1), fr(e["credit_restant_estime_usd"], 1)))
if faits:
    for v in vids:
        d = json.load(open(f"{RES}/pq_dev_{v}.json")); i = json.load(open(f"{RES}/variant_{v}.json"))["info"]; a = d["agentic"]
        try: tc = json.load(open(f"{RES}/toolcalls_{v}.json"))["score"]
        except Exception: tc = {}
        P = SP["points"][v]
        print("%-5s cœur %.4f Go | agentique %.4f [%.3f ; %.3f] | écrits %.4f | lus %.4f | outil %.4f | globale %.4f | jeton %.4f | top-1 %.2f %% | valides %s | octets/jeton %.3f Go | MTP %.1f %% (%s)" % (
            v, i["core_bytes_real"] / 1e9, d["by_domain"]["agentic"]["kl"], *d["ci"]["agentic"]["ci95"], a["written"]["kl"], a["read"]["kl"], a["by_segment"]["tool_response"]["kl"], d["kl_macro"], d["kl_token"], 100 * d["agree_token"],
            ("%.1f %%" % (100 * tc["valide"])) if tc else "—", P["bytes_per_token"] / 1e9, 100 * P["acceptance_used"], P["acceptance_source"]))
        print("      " + " ; ".join("%s : %s" % (n.replace(" Go", ""), ("%.0f [%.0f ; %.0f] MTP %.0f, marge 32 k %+.2f" % (r["central"], r["pess"], r["opt"], r["central_mtp"], r["headroom_32k_gb"])) if r["fits_4k"] else "non") for n, r in P["machines"].items()))
    # pentes entre tailles voisines (pour la lecture de la courbe)
    R = [(json.load(open(f"{RES}/variant_{v}.json"))["info"]["core_bytes_real"] / 1e9, json.load(open(f"{RES}/pq_dev_{v}.json"))) for v in vids]
    for (c0, d0), (c1, d1) in zip(R, R[1:]):
        w0, w1 = d0["agentic"]["written"]["kl"], d1["agentic"]["written"]["kl"]; g0, g1 = d0["kl_macro"], d1["kl_macro"]; a0, a1 = d0["by_domain"]["agentic"]["kl"], d1["by_domain"]["agentic"]["kl"]
        print("%.2f -> %.2f Go : agentique %+.1f %% (%+.1f %% par Go) | écrits %+.1f %% (%+.1f %% par Go) | globale %+.1f %% (%+.1f %% par Go)" % (
            c0, c1, 100 * (a1 / a0 - 1), 100 * ((a1 / a0) ** (1 / (c1 - c0)) - 1), 100 * (w1 / w0 - 1), 100 * ((w1 / w0) ** (1 / (c1 - c0)) - 1), 100 * (g1 / g0 - 1), 100 * ((g1 / g0) ** (1 / (c1 - c0)) - 1)))
    import glob
    CONF = {}
    for f_ in sorted(glob.glob(RES + "/confirmation_*.json")): CONF.update(json.load(open(f_))["resultats"])
    for v in vids:
        if v in CONF:
            c = CONF[v]; d = json.load(open(f"{RES}/pq_dev_{v}.json"))
            print("%-5s conf : agentique %.4f (dev %.4f, %+.1f %%) | écrits %.4f (dev %.4f) | globale %.4f (dev %.4f, %+.1f %%) | top-1 %.1f %%" % (v, c["by_domain"]["agentic"]["kl"], d["by_domain"]["agentic"]["kl"],
                  100 * (c["by_domain"]["agentic"]["kl"] / d["by_domain"]["agentic"]["kl"] - 1), c["agentic"]["written"]["kl"], d["agentic"]["written"]["kl"], c["kl_macro"], d["kl_macro"], 100 * (c["kl_macro"] / d["kl_macro"] - 1), 100 * c["agree_token"]))
    sys.exit(0)
# --- nombres cités dans le texte des gabarits : {{n:VID:clé}} (sélection), {{c:VID:clé}} (confirmation), {{ci:VID:ag|gl}}, {{div:A:B:clé}}
# (KL de A / KL de B), {{pct:A:B:clé}} (variation de A à B), {{v:VID:machine:clé}} (mémoire et vitesse estimées), {{a:VID}} (acceptation
# MTP mesurée), {{au:VID}} (acceptation utilisée par le modèle), {{p:VID}} / {{p3:VID}} (paquet complet avec table PLE à 4 / 3 bits),
# {{core:VID}}, {{tc:VID:clé}} (appels d'outil), {{oct:VID}} (octets lus par jeton). Tout vient des JSON de results/.
import re, glob
DEV = {v: json.load(open(f"{RES}/pq_dev_{v}.json")) for v in vids}; INFO = {v: json.load(open(f"{RES}/variant_{v}.json"))["info"] for v in vids}
CONF = {}
for f_ in sorted(glob.glob(RES + "/confirmation_*.json")): CONF.update(json.load(open(f_))["resultats"])
TCS = {}
for v in vids:
    try: TCS[v] = json.load(open(f"{RES}/toolcalls_{v}.json"))["score"]
    except Exception: pass
PLEB = {p["bits"]: p["real_bytes"] for p in c["points"]}; VIS = json.load(open(RES + "/fixed_blocks.json"))["vision"]["total_bytes"]
MK = {"m3090": "RTX 3090 24 Go", "m3060": "RTX 3060 12 Go", "m4070": "RTX 4070 12 Go", "m5070": "RTX 5070 12 Go", "m4060": "RTX 4060 Ti 16 Go", "m5060": "RTX 5060 Ti 16 Go",
      "mM3": "MacBook Air M3 24 Go", "m3060ti": "RTX 3060 Ti 8 Go", "mM4": "MacBook M4 16 Go"}
DOMK = {"rais": "reasoning", "code": "code", "math": "math", "conv": "conversation", "multi": "multilingual", "ency": "encyclopedic", "long": "long"}
def kl(d, key):
    if key in DOMK: return d["by_domain"][DOMK[key]]["kl"]
    if key.startswith("seg_"): return d["agentic"]["by_segment"][key[4:]]["kl"]
    return {"ag": d["by_domain"]["agentic"]["kl"], "ec": d["agentic"]["written"]["kl"], "lus": d["agentic"]["read"]["kl"], "outil": d["agentic"]["by_segment"]["tool_response"]["kl"],
            "gl": d["kl_macro"], "jeton": d["kl_token"], "top1": 100 * d["agree_token"]}[key]
def dec(key): return 4 if key == "ec" or key.startswith("seg_model") else 1 if key == "top1" else 3
def sgn(x, n=0): return (("%+." + str(n) + "f") % x).replace("-", "−").replace(".", ",")
def resolve(m):
    t = [ALIAS.get(x, x) for x in m.group(1).split(":")]; k = t[0]
    if k in ("c", "cpct") and ALIAS and t[1] not in CONF: return "(scellé)"          # essai seulement : confirmation pas encore lue
    if k == "n": return fr(kl(DEV[t[1]], t[2]), dec(t[2]))
    if k == "c": return fr(kl(CONF[t[1]], t[2]), dec(t[2]))
    if k == "ci": lo, hi = DEV[t[1]]["ci"][{"ag": "agentic", "gl": "macro"}[t[2]]]["ci95"]; return "[%s ; %s]" % (fr(lo), fr(hi))
    if k == "div": return fr(kl(DEV[t[1]], t[3]) / kl(DEV[t[2]], t[3]), 1)
    if k == "pct": return sgn(100 * (kl(DEV[t[2]], t[3]) / kl(DEV[t[1]], t[3]) - 1)) + " %"
    if k == "cpct": return sgn(100 * (kl(CONF[t[1]], t[2]) / kl(DEV[t[1]], t[2]) - 1), 1) + " %"
    if k == "v":
        r = SP["points"][t[1]]["machines"][MK[t[2]]]; key = t[3]
        if key in ("c", "mtp", "pess", "opt"): return "%.0f" % r[{"c": "central", "mtp": "central_mtp", "pess": "pess", "opt": "opt"}[key]]
        if key == "marge32": return fr(r["headroom_32k_gb"], 1)
        if key == "marge4": return fr(r["headroom_4k_gb"], 1)
        if key == "ctx": return "%d" % (r["max_ctx_tokens"] // 1000)
        if key in ("hc", "hp", "ho"): return "%.0f" % r["hybrid"][{"hc": "central", "hp": "pess", "ho": "opt"}[key]]
        if key == "hf": return "%.0f" % (100 * r["hybrid"]["expert_fraction_vram"])
        if key == "hcold": return "%.0f" % (100 * r["hybrid"]["cold_activation_fraction"])
    if k == "a" and ALIAS and t[1] not in acc: return fr(100 * SP["points"][t[1]]["acceptance_used"], 1)      # essai seulement
    if k == "a": return fr(100 * acc[t[1]]["acceptance"], 1)
    if k == "au": return fr(100 * SP["points"][t[1]]["acceptance_used"], 1)
    if k == "p": return fr((INFO[t[1]]["core_bytes_real"] + PLEB[4.0] + VIS) / 1e9, 1)
    if k == "p3": return fr((INFO[t[1]]["core_bytes_real"] + PLEB[3.0] + VIS) / 1e9, 1)
    if k == "core": return fr(INFO[t[1]]["core_bytes_real"] / 1e9, 2)
    if k == "tc": return fr(100 * TCS[t[1]][t[2]], 1)
    if k == "oct": return fr(SP["points"][t[1]]["bytes_per_token"] / 1e9, 2)
    if k == "ecart": return fr(max(abs(100 * INFO[v]["core_dev_rel"]) for v in vids if INFO[v].get("core_dev_rel") is not None), 3)   # {{ecart:max}}
    raise KeyError(m.group(0))
parts = open(GAB + "/rapport_sections_7_9.md").read().split("\n## 9. ")
rep = {"{{PLE}}": PLE, "{{MTP}}": MTP, "{{ETALONNAGE}}": CAL, "{{HEURES}}": fr(b["heures_ecoulees"], 1), "{{DOLLARS}}": fr(b["depense_estimee_usd"], 1), "{{RESTE}}": fr(b["credit_restant_estime_usd"], 1), "{{BUDGET}}": "\n".join(B),
       "{{SECTIONS_1_6}}": open(GAB + "/rapport_sections_1_6.md").read().strip(), "{{SECTIONS_7_8}}": parts[0].strip()}
for k, x in T.items(): rep["{{T:%s}}" % k] = x
for src, dst in (("GRILLE_gabarit.md", "GRILLE_TAILLE_KL_VITESSE.md"), ("RAPPORT_gabarit.md", "RAPPORT_FORMIC_V2_PHASE1.md")):
    p = GAB + "/" + src
    if not os.path.exists(p): continue
    s = open(p).read()
    for k, x in rep.items(): s = s.replace(k, x)
    s = re.sub(r"\{\{([a-z0-9]+:[^}]+)\}\}", resolve, s)
    assert "{{" not in s and "⟦" not in s, [l for l in s.split("\n") if "{{" in l or "⟦" in l][:5]
    open(OUT + "/" + dst, "w").write(s); print("écrit", OUT + "/" + dst, len(s), "caractères,", s.count("\n"), "lignes")
