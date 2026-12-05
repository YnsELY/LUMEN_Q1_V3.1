"""Formic V2 — tableaux Markdown tirés des JSON de results/ (dérivé de formic_inkling/lab/tables_ink.py). CPU seulement.
Usage : python -B 060_tables.py dev VID1 VID2 ...   |   python -B 060_tables.py conf VID1 VID2 ...  (après le gel seulement)"""
import json, sys, os
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; SEALED = "/workspace/work_v2/sealed"
part = sys.argv[1]; vids = sys.argv[2:]
if part == "conf": assert os.path.exists(RES + "/selection.lock.json"), "la confirmation ne se lit qu'après le gel de la sélection"
def load(v): return json.load(open(f"{RES}/pq_dev_{v}.json" if part == "dev" else f"{SEALED}/pq_conf_{v}.json"))
def fr(x, n=3): return ("%." + str(n) + "f") % x if x == x else "—"
R = {v: load(v) for v in vids}
V = {}
for v in vids:
    try: V[v] = json.load(open(f"{RES}/variant_{v}.json"))
    except Exception: V[v] = None
DOM = ["agentic", "reasoning", "code", "math", "conversation", "multilingual", "encyclopedic", "long"]
SEGS = ["model_text", "model_thinking", "model_tool_call", "user", "tools_decl", "tool_response", "system", "special"]
print(f"#### P-Q {part} : ensemble\n")
print("| Modèle | cœur réel (octets) | KL agentique [IC 95 %] | écrits | lus | réponses d'outil | KL globale [IC 95 %] | KL par jeton | top-1 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for v, r in R.items():
    core = V[v]["info"]["core_bytes_real"] if V[v] else 0
    a = r["agentic"]; ci = r["ci"]
    print("| %s | %s | %s [%s ; %s] | %s | %s | %s | %s [%s ; %s] | %s | %.1f %% |" % (v, f"{core:,}".replace(",", " "), fr(r["by_domain"]["agentic"]["kl"]), fr(ci["agentic"]["ci95"][0]), fr(ci["agentic"]["ci95"][1]),
          fr(a["written"]["kl"], 4), fr(a["read"]["kl"]), fr(a["by_segment"]["tool_response"]["kl"]), fr(r["kl_macro"]), fr(ci["macro"]["ci95"][0]), fr(ci["macro"]["ci95"][1]), fr(r["kl_token"]), 100 * r["agree_token"]))
print(f"\n#### P-Q {part} : par domaine (KL)\n")
print("| Modèle | " + " | ".join(DOM) + " |"); print("|---|" + "---:|" * len(DOM))
for v, r in R.items(): print("| %s | " % v + " | ".join(fr(r["by_domain"][d]["kl"]) for d in DOM) + " |")
print(f"\n#### P-Q {part} : agentique par segment (KL ; positions)\n")
print("| Modèle | " + " | ".join(SEGS) + " | écrits | lus | existantes | écrites par le BF16 |"); print("|---|" + "---:|" * (len(SEGS) + 4))
for v, r in R.items():
    a = r["agentic"]
    print("| %s | " % v + " | ".join(fr(a["by_segment"][s]["kl"], 4 if a["by_segment"][s]["kl"] < 0.2 else 3) for s in SEGS) + " | %s | %s | %s | %s |" % (
        fr(a["written"]["kl"], 4), fr(a["read"]["kl"]), fr(a["by_kind"]["existing"]["kl"]), fr(a["by_kind"]["teacher_generated"]["kl"])))
r0 = next(iter(R.values())); a = r0["agentic"]
print("| positions | " + " | ".join(str(a["by_segment"][s]["positions"]) for s in SEGS) + " | %d | %d | %d fen. | %d fen. |" % (a["written"]["positions"], a["read"]["positions"], a["by_kind"]["existing"]["windows"], a["by_kind"]["teacher_generated"]["windows"]))
if part == "dev" and len(vids) > 1:
    print(f"\n#### Comparaisons (rapport des KL − 1, IC 95 % apparié par fenêtre)\n")
    print("| Variante | contre | KL agentique | jetons écrits | KL globale | KL par jeton | réponses d'outil | règle enregistrée |"); print("|---|---|---:|---:|---:|---:|---:|---|")
    for f in sorted(os.listdir(RES)):
        if not (f.startswith("compare_") and f.endswith("_dev.json")): continue
        v, ref = f[len("compare_"):-len("_dev.json")].split("_vs_")
        if v not in vids: continue
        c = json.load(open(f"{RES}/{f}")); g = lambda k: "%+.1f %% [%+.1f ; %+.1f]" % (100 * c[k]["gain"], 100 * c[k]["ci95"][0], 100 * c[k]["ci95"][1])
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (v, ref, g("agentic"), g("agentic_written"), g("macro"), g("token"), g("seg:tool_response"), "retenue" if c["rule"]["retained"] else "non retenue"))
