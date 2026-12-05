"""Formic V2 — tableaux de la grille de décision (mandat § 8) à partir des JSON de results/. CPU seulement.
Usage : python -B 061_grille.py R6p3 R8p5 R10 R11 R14 R18   (lit variant_*, pq_dev_*, toolcalls_*, vitesse.json, ple_courbe.json ;
ajoute la confirmation si results/selection.lock.json existe)."""
import json, sys, os
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; SEALED = "/workspace/work_v2/sealed"
vids = sys.argv[1:]; locked = os.path.exists(RES + "/selection.lock.json")
def fr(x, n=3): return (("%." + str(n) + "f") % x).replace(".", ",") if x == x else "—"
def go(b): return fr(b / 1e9, 2)
V = {v: json.load(open(f"{RES}/variant_{v}.json")) for v in vids}; D = {v: json.load(open(f"{RES}/pq_dev_{v}.json")) for v in vids}
C = {v: json.load(open(f"{SEALED}/pq_conf_{v}.json")) for v in vids} if locked else {}
TC = {}
for v in vids:
    try: TC[v] = json.load(open(f"{RES}/toolcalls_{v}.json"))["score"]
    except Exception: TC[v] = None
tb = json.load(open(RES + "/toolcalls_BF16.json"))["score"]
SP = json.load(open(RES + "/vitesse.json")) if os.path.exists(RES + "/vitesse.json") else None
ple = json.load(open(RES + "/ple_choice.json")); fixed = json.load(open(RES + "/fixed_blocks.json"))
try: PLE4 = next(p["real_bytes"] for p in json.load(open(RES + "/ple_courbe.json"))["points"] if p["bits"] == 4.0)
except Exception: PLE4 = 160003584 * 128 * 4 // 8
VIS = fixed["vision"]["total_bytes"]
print("### Grille : taille → KL → vitesse (sélection P-Q dev%s)\n" % (" et confirmation" if locked else ""))
h = ["Cœur en VRAM (réel)", "Experts / denses / hc (bpw réels)", "Table PLE", "Paquet complet", "**KL agentique** dev [IC 95 %]", "KL jetons écrits", "KL réponses d'outil", "KL globale dev [IC 95 %]"]
if locked: h += ["KL agentique conf", "KL écrits conf", "KL globale conf"]
h += ["Appels valides (BF16 %s %%)" % fr(100 * tb["valide"], 1), "Appels comme le BF16"]
print("| " + " | ".join(h) + " |"); print("|" + "---|" * len(h))
import collections
def fam(k):
    if ".mlp.experts." in k: return "experts"
    if "hyper_connection" in k: return "hc"
    if ".linear_attn." in k or ".self_attn." in k or "shared_expert" in k or k == "lm_head": return "denses"
    return "autre"
for v in vids:
    i = V[v]["info"]; d = D[v]; a = d["agentic"]
    m = json.load(open(f"{RES}/manifests/manifest_{v}.json")); B = collections.Counter(); N = collections.Counter()
    for k, e in m.items():
        if e["kind"] == "e8": B[fam(k)] += e["bytes"]; N[fam(k)] += e["shape"][0] * e["shape"][1]
    bp = " / ".join(fr(8 * B[f] / N[f], 2) if N[f] else "BF16" for f in ("experts", "denses", "hc"))
    row = ["**%s Go** (%s)" % (go(i["core_bytes_real"]), v), bp, "4 bits, %s Go, RAM ou SSD" % go(PLE4), "%s Go" % go(i["core_bytes_real"] + PLE4 + VIS),
           "**%s** [%s ; %s]" % (fr(d["by_domain"]["agentic"]["kl"]), fr(d["ci"]["agentic"]["ci95"][0]), fr(d["ci"]["agentic"]["ci95"][1])), fr(a["written"]["kl"], 4), fr(a["by_segment"]["tool_response"]["kl"]),
           "%s [%s ; %s]" % (fr(d["kl_macro"]), fr(d["ci"]["macro"]["ci95"][0]), fr(d["ci"]["macro"]["ci95"][1]))]
    if locked:
        c = C[v]["conf"] if "conf" in C[v] else C[v]; row += [fr(c["by_domain"]["agentic"]["kl"]), fr(c["agentic"]["written"]["kl"], 4), fr(c["kl_macro"])]
    t = TC[v]; row += ["%s %%" % fr(100 * t["valide"], 1) if t else "non mesuré", "%s %%" % fr(100 * t["comme_bf16"], 1) if t else "non mesuré"]
    print("| " + " | ".join(row) + " |")
print("\n### Par domaine (KL, sélection)\n")
DOM = ["agentic", "reasoning", "code", "math", "conversation", "multilingual", "encyclopedic", "long"]
print("| Taille | " + " | ".join(DOM) + " | top-1 par jeton |"); print("|---|" + "---:|" * (len(DOM) + 1))
for v in vids: print("| %s Go | " % go(V[v]["info"]["core_bytes_real"]) + " | ".join(fr(D[v]["by_domain"][d]["kl"]) for d in DOM) + " | %s %% |" % fr(100 * D[v]["agree_token"], 1))
print("\n### Agentique par segment (KL, sélection)\n")
SEGS = ["model_text", "model_thinking", "model_tool_call", "user", "tools_decl", "tool_response", "system", "special"]
print("| Taille | " + " | ".join(SEGS) + " | écrits | lus |"); print("|---|" + "---:|" * (len(SEGS) + 2))
for v in vids:
    a = D[v]["agentic"]; print("| %s Go | " % go(V[v]["info"]["core_bytes_real"]) + " | ".join(fr(a["by_segment"][s]["kl"], 4 if a["by_segment"][s]["kl"] < 0.2 else 3) for s in SEGS) + " | %s | %s |" % (fr(a["written"]["kl"], 4), fr(a["read"]["kl"])))
if SP:
    print("\n### Machines : ce qui tient et vitesse estimée (jetons/s : central [pessimiste ; optimiste], puis central avec spéculation MTP)\n")
    names = list(next(iter(SP["points"].values()))["machines"].keys())
    print("| Taille | Octets lus par jeton | " + " | ".join(names) + " |"); print("|---|---:|" + "---|" * len(names))
    for v in vids:
        if v not in SP["points"]: continue
        P = SP["points"][v]; cells = []
        for n in names:
            r = P["machines"][n]
            cells.append(("tient%s ; ~%.0f [%.0f ; %.0f] ; MTP ~%.0f" % ("" if r["fits_32k"] else " (4 k seulement)", r["central"], r["pess"], r["opt"], r["central_mtp"])) if r["fits_4k"] else "**ne tient pas** (%+.1f Go)" % r["headroom_4k_gb"])
        print("| %s Go | %s Go | " % (go(P["core_bytes"]), fr(P["bytes_per_token"] / 1e9, 2)) + " | ".join(cells) + " |")
