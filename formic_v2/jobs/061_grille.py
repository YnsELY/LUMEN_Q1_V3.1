"""Formic V2 — tableaux de la grille de décision (mandat § 8) à partir des JSON de results/. CPU seulement.
Usage : python -B 061_grille.py R6p3 R10 R11 R14 R15 R18 R21   (lit variant_*, pq_dev_*, toolcalls_*, vitesse.json, ple_courbe.json).
La confirmation n'est prise que dans results/confirmation_*.json, c'est-à-dire pour les tailles dont le résultat scellé a été lu
officiellement par 062_gel.py ; les autres restent « scellé ». Écrit aussi results/grille_tables.json (une entrée par tableau)."""
import json, sys, os, glob, collections
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
vids = sys.argv[1:]
def fr(x, n=3): return (("%." + str(n) + "f") % x).replace(".", ",") if x == x else "—"
def go(b): return fr(b / 1e9, 2)
V = {v: json.load(open(f"{RES}/variant_{v}.json")) for v in vids}; D = {v: json.load(open(f"{RES}/pq_dev_{v}.json")) for v in vids}
CONF = {}
for f in sorted(glob.glob(RES + "/confirmation_*.json")): CONF.update(json.load(open(f))["resultats"])
TC = {}
for v in vids:
    try: TC[v] = json.load(open(f"{RES}/toolcalls_{v}.json"))["score"]
    except Exception: TC[v] = None
tb = json.load(open(RES + "/toolcalls_BF16.json"))["score"]
SP = json.load(open(RES + "/vitesse.json")) if os.path.exists(RES + "/vitesse.json") else None
fixed = json.load(open(RES + "/fixed_blocks.json"))
try: PLE4 = next(p["real_bytes"] for p in json.load(open(RES + "/ple_courbe.json"))["points"] if p["bits"] == 4.0)
except Exception: PLE4 = 160003584 * 128 * 4 // 8
VIS = fixed["vision"]["total_bytes"]
core = {v: V[v]["info"]["core_bytes_real"] for v in vids}
def nv(v): return " (non viable)" if TC.get(v) and TC[v]["valide"] < 0.3 else ""
T = collections.OrderedDict()
def table(name, head, rows, align=None):
    L = ["| " + " | ".join(head) + " |", "|" + "".join((a if align else "---") + "|" for a in (align or head))]
    L += ["| " + " | ".join(r) + " |" for r in rows]; T[name] = "\n".join(L)
def fam(k):
    if ".mlp.experts." in k: return "experts"
    if "hyper_connection" in k: return "hc"
    if ".linear_attn." in k or ".self_attn." in k or "shared_expert" in k or k == "lm_head": return "denses"
    return "autre"
def bpws(v):
    m = json.load(open(f"{RES}/manifests/manifest_{v}.json")); B = collections.Counter(); N = collections.Counter()
    for k, e in m.items():
        if e["kind"] == "e8": B[fam(k)] += e["bytes"]; N[fam(k)] += e["shape"][0] * e["shape"][1]
    return " / ".join(fr(8 * B[f] / N[f], 2) if N[f] else "BF16" for f in ("experts", "denses", "hc"))
# ---- machines : cellules
CLASSES = collections.OrderedDict([("12 Go (RTX 3060, 4070, 5070)", ["RTX 3060 12 Go", "RTX 4070 12 Go", "RTX 5070 12 Go"]), ("16 Go (RTX 4060 Ti, 5060 Ti)", ["RTX 4060 Ti 16 Go", "RTX 5060 Ti 16 Go"]),
                                   ("RTX 3090 24 Go", ["RTX 3090 24 Go"]), ("MacBook Air M3 24 Go", ["MacBook Air M3 24 Go"]), ("RTX 3060 Ti 8 Go", ["RTX 3060 Ti 8 Go"])])
def rng(xs): a, b = round(min(xs)), round(max(xs)); return "%d" % a if a == b else "%d à %d" % (a, b)
def fit_txt(r):
    if r["fits_32k"]: return "tient"
    if r["fits_4k"]: return "tient jusqu'à ~%d k jetons" % (r["max_ctx_tokens"] // 1000)
    return None
def cell_class(v, names):
    P = SP["points"][v]["machines"]; r = P[names[0]]; f = fit_txt(r)
    if f is None: return "**ne tient pas** (%s Go)" % fr(r["headroom_4k_gb"], 1).replace("-", "−")
    return "%s ; ~%s → %s j/s" % (f, rng([P[n]["central"] for n in names]), rng([P[n]["central_mtp"] for n in names]))
def cell_full(v, n):
    r = SP["points"][v]["machines"][n]; f = fit_txt(r)
    if f is None: return "**ne tient pas** (%s Go)" % fr(r["headroom_4k_gb"], 1).replace("-", "−")
    return "%s ; ~%.0f [%.0f ; %.0f] ; MTP ~%.0f" % (f, r["central"], r["pess"], r["opt"], r["central_mtp"])
# ---- 1. grille compacte au format du mandat § 8
rows = []
for v in vids:
    d = D[v]; a = d["agentic"]; t = TC[v]
    row = ["**%s Go**%s" % (go(core[v]), nv(v)), "4 bits, %s Go, RAM (SSD sur Mac)" % go(PLE4), "%s Go" % go(core[v] + PLE4 + VIS),
           "**%s** [%s ; %s]" % (fr(d["by_domain"]["agentic"]["kl"]), fr(d["ci"]["agentic"]["ci95"][0]), fr(d["ci"]["agentic"]["ci95"][1])), fr(a["written"]["kl"], 4), fr(a["by_segment"]["tool_response"]["kl"]),
           "%s [%s ; %s]" % (fr(d["kl_macro"]), fr(d["ci"]["macro"]["ci95"][0]), fr(d["ci"]["macro"]["ci95"][1])), "%s %%" % fr(100 * t["valide"], 1) if t else "non mesuré"]
    if SP: row += [cell_class(v, names) for names in CLASSES.values()]
    rows.append(row)
head = ["Cœur en VRAM", "Table PLE (débit, taille, où)", "Paquet complet", "**KL agentique** [IC 95 %]", "KL jetons écrits", "KL réponses d'outil", "KL globale [IC 95 %]", "Appels valides (BF16 %s %%)" % fr(100 * tb["valide"], 1)]
if SP: head += list(CLASSES.keys())
table("compacte", head, rows)
# ---- 2. détail des KL : sélection et confirmation
rows = []
for v in vids:
    d = D[v]; a = d["agentic"]; t = TC[v]; c = CONF.get(v)
    row = ["**%s Go** (%s)%s" % (go(core[v]), v, nv(v)), bpws(v), "%s [%s ; %s]" % (fr(d["by_domain"]["agentic"]["kl"]), fr(d["ci"]["agentic"]["ci95"][0]), fr(d["ci"]["agentic"]["ci95"][1])), fr(a["written"]["kl"], 4), fr(a["read"]["kl"]),
           "%s [%s ; %s]" % (fr(d["kl_macro"]), fr(d["ci"]["macro"]["ci95"][0]), fr(d["ci"]["macro"]["ci95"][1])), fr(d["kl_token"]), "%s %%" % fr(100 * d["agree_token"], 1)]
    if c: row += ["%s [%s ; %s]" % (fr(c["by_domain"]["agentic"]["kl"]), fr(c["ci"]["agentic"]["ci95"][0]), fr(c["ci"]["agentic"]["ci95"][1])), fr(c["agentic"]["written"]["kl"], 4), fr(c["agentic"]["by_segment"]["tool_response"]["kl"]),
                  "%s [%s ; %s]" % (fr(c["kl_macro"]), fr(c["ci"]["macro"]["ci95"][0]), fr(c["ci"]["macro"]["ci95"][1])), "%s %%" % fr(100 * c["agree_token"], 1)]
    else: row += ["scellé"] * 5
    rows.append(row)
table("kl", ["Cœur (réel)", "Experts / denses / hc (bpw réels)", "KL agentique dev [IC 95 %]", "écrits dev", "lus dev", "KL globale dev [IC 95 %]", "KL par jeton dev", "top-1 dev",
             "KL agentique conf [IC 95 %]", "écrits conf", "réponses d'outil conf", "KL globale conf [IC 95 %]", "top-1 conf"], rows)
# ---- 3. appels d'outil
rows = [["BF16 (professeur)", "%s %%" % fr(100 * tb["parse"], 1), "%s %%" % fr(100 * tb["outil"], 1), "%s %%" % fr(100 * tb["valide"], 1), "—"]]
for v in vids:
    t = TC[v]
    if t: rows.append(["%s Go%s" % (go(core[v]), nv(v)), "%s %%" % fr(100 * t["parse"], 1), "%s %%" % fr(100 * t["outil"], 1), "%s %%" % fr(100 * t["valide"], 1), "%s %%" % fr(100 * t["comme_bf16"], 1)])
table("appels", ["Modèle", "Appel bien formé", "Fonctions attendues", "Arguments attendus (« valides »)", "Mêmes appels que le BF16"], rows, ["---", "---:", "---:", "---:", "---:"])
# ---- 4. domaines et segments
DOM = ["agentic", "reasoning", "code", "math", "conversation", "multilingual", "encyclopedic", "long"]
table("domaines", ["Cœur"] + ["agentique", "raisonnement", "code", "math", "conversation", "multilingue", "encyclopédique", "long contexte"] + ["top-1 par jeton"],
      [["%s Go%s" % (go(core[v]), nv(v))] + [fr(D[v]["by_domain"][d]["kl"]) for d in DOM] + ["%s %%" % fr(100 * D[v]["agree_token"], 1)] for v in vids], ["---"] + ["---:"] * 9)
SEGS = ["model_text", "model_thinking", "model_tool_call", "user", "tools_decl", "tool_response", "system", "special"]
table("segments", ["Cœur", "texte du modèle", "raisonnement", "appels d'outil", "utilisateur", "déclarations d'outils", "réponses d'outil", "système", "spéciaux", "**écrits**", "**lus**"],
      [["%s Go%s" % (go(core[v]), nv(v))] + [fr(D[v]["agentic"]["by_segment"][s]["kl"], 4 if D[v]["agentic"]["by_segment"][s]["kl"] < 0.2 else 3) for s in SEGS] + [fr(D[v]["agentic"]["written"]["kl"], 4), fr(D[v]["agentic"]["read"]["kl"])] for v in vids],
      ["---"] + ["---:"] * 10)
if SP:
    # ---- 5. machines : détail
    names = list(SP["machines"].keys())
    table("machines", ["Cœur", "Octets lus par jeton", "Acceptation MTP"] + names,
          [["%s Go%s" % (go(core[v]), nv(v)), "%s Go" % fr(SP["points"][v]["bytes_per_token"] / 1e9, 2), "%s %% (%s)" % (fr(100 * SP["points"][v]["acceptance_used"], 1), SP["points"][v]["acceptance_source"])] + [cell_full(v, n) for n in names] for v in vids if v in SP["points"]])
    # ---- 6. seuils par machine
    def big(ok):
        if not ok: return "aucun"
        b = max(ok, key=lambda v: core[v]); return "%s Go%s" % (go(core[b]), nv(b))
    rows = []
    for n in names:
        m = SP["machines"][n]; ok32 = [v for v in vids if core[v] <= m["max_core_32k"]]; ok4 = [v for v in vids if core[v] <= m["max_core_4k"]]
        rows.append([n, "%d Gio = %s Go" % (m["mem_gib"], fr(m["mem_gib"] * 2 ** 30 / 1e9, 2)), "%s Go" % go(m["cap_bytes"]), "%s Go" % go(m["max_core_4k"]), "%s Go" % go(m["max_core_32k"]),
                     big(ok32), big(ok4)])
    table("seuils", ["Machine", "Mémoire", "Utilisable pour le modèle", "Cœur maximal à 4 k jetons", "Cœur maximal à 32 k jetons", "Plus gros cœur mesuré qui tient à 32 k", "à 4 k"], rows, ["---", "---", "---:", "---:", "---:", "---:", "---:"])
if SP:
    # ---- 7. résumé (une ligne par taille : KL et machines où le cœur tient)
    SHORT = collections.OrderedDict([("cartes de 8 Gio", "RTX 3060 Ti 8 Go"), ("12 Gio", "RTX 3060 12 Go"), ("16 Gio", "RTX 4060 Ti 16 Go"), ("RTX 3090", "RTX 3090 24 Go"), ("MacBook Air M3 24 Gio", "MacBook Air M3 24 Go")])
    def fits_on(v):
        o = []
        for lab, n in SHORT.items():
            r = SP["points"][v]["machines"][n]
            if r["fits_32k"]: o.append(lab)
            elif r["fits_4k"]: o.append("%s (≤ %d k jetons)" % (lab, r["max_ctx_tokens"] // 1000))
        return ", ".join(o) or "—"
    rows = []
    for v in vids:
        d = D[v]; t = TC[v]
        rows.append(["**%s Go**%s" % (go(core[v]), nv(v)), "%s Go" % go(core[v] + PLE4 + VIS), "**%s** [%s ; %s]" % (fr(d["by_domain"]["agentic"]["kl"]), fr(d["ci"]["agentic"]["ci95"][0]), fr(d["ci"]["agentic"]["ci95"][1])),
                     fr(d["agentic"]["written"]["kl"], 4), "%s [%s ; %s]" % (fr(d["kl_macro"]), fr(d["ci"]["macro"]["ci95"][0]), fr(d["ci"]["macro"]["ci95"][1])), "%s %%" % fr(100 * d["agree_token"], 1),
                     "%s %%" % fr(100 * t["valide"], 1) if t else "non mesuré", fits_on(v)])
    table("resume", ["Cœur en VRAM", "Paquet complet (table PLE à 4 bits)", "KL agentique [IC 95 %]", "KL jetons écrits", "KL globale [IC 95 %]", "Top-1", "Appels valides (BF16 %s %%)" % fr(100 * tb["valide"], 1), "Le cœur tient en entier sur (estimé, contexte de 32 k jetons sauf mention)"], rows,
          ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---"])
if SP:
    # ---- 8. mode hybride (estimé, non testé) : couples (machine, taille) où le cœur ne tient pas mais où au moins 55 % des experts tiennent en VRAM
    rows = []
    for n in ["RTX 3060 Ti 8 Go", "RTX 3060 12 Go", "RTX 5070 12 Go", "RTX 4060 Ti 16 Go", "RTX 5060 Ti 16 Go"]:
        ok = [v for v in vids if SP["points"][v]["machines"][n]["fits_4k"]]; best = max(ok, key=lambda v: core[v]) if ok else None
        for v in vids:
            r = SP["points"][v]["machines"][n]; h = r.get("hybrid")
            if not h or h["expert_fraction_vram"] < 0.55: continue
            d = D[v]
            rows.append([n, "%s Go" % go(core[v]), "%s / %s" % (fr(d["agentic"]["written"]["kl"], 4), fr(d["kl_macro"])), "%s %%" % fr(100 * h["expert_fraction_vram"], 0), "%s %%" % fr(100 * h["cold_activation_fraction"], 1),
                         "%s (%s Mo)" % (fr(h["cold_reads_per_token"], 0), fr(h["cold_bytes_per_token"] / 1e6, 0)), "~%.0f [%.0f ; %.0f]" % (h["central"], h["pess"], h["opt"]),
                         ("%s Go%s : %s / %s ; ~%.0f j/s" % (go(core[best]), nv(best), fr(D[best]["agentic"]["written"]["kl"], 4), fr(D[best]["kl_macro"]), SP["points"][best]["machines"][n]["central"])) if best else "aucun cœur mesuré ne tient"])
    table("hybride", ["Machine", "Cœur", "KL écrits / globale (mesuré)", "Experts en VRAM", "Activations hors VRAM (mesuré sur la calibration)", "Lectures par le PCIe par jeton", "Vitesse estimée sans MTP [pessimiste ; optimiste]", "Pour comparer : plus gros cœur mesuré qui tient en entier"], rows)
json.dump(T, open(RES + "/grille_tables.json", "w"), indent=1, ensure_ascii=False)
for k, s in T.items(): print("### %s\n\n%s\n" % (k, s))
